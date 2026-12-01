"""Step 4b - evaluate the registered champion on the held-out test split.

Outputs (reports/model/): results table (both models), calibration / ROC / PR figures,
segment error analysis (income band, contract type, region rating), SHAP global importance
and per-applicant explanations (reason codes). Figures are also logged to the champion run.
"""
from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from crp.config import load_config, p, read_json, write_json
from crp.features.build import load_features
from crp.features.registry import load_registry
from crp.models.metrics import calibration_table, ks_statistic, recall_at_approval
from crp.models.train import load_champion, model_features, prepare_X
from crp.split import labelled_splits
from crp.viz import BLUE, INK2, ORANGE, save, style

log = logging.getLogger(__name__)
SEGMENTS = {"income_band": "Income band (train quintiles)", "contract_type": "Contract type",
            "region_rating_client": "Region rating (1 best - 3 worst)"}


def segment_table(df: pd.DataFrame, y, pred, seg: str, threshold: float) -> pd.DataFrame:
    rows = []
    for level, idx in df.groupby(seg, observed=True).groups.items():
        yy, pp = y.loc[idx].to_numpy(), pred.loc[idx].to_numpy()
        r = recall_at_approval(yy, pp, 0.8, threshold=threshold)
        both = 0 < yy.sum() < len(yy)
        rows.append({"segment": seg, "level": str(level), "n": len(idx), "default_rate": yy.mean(),
                     "mean_pred": pp.mean(), "roc_auc": roc_auc_score(yy, pp) if both else np.nan,
                     "ks": ks_statistic(yy, pp) if both else np.nan,
                     "approval_rate": r["approval_rate_actual"], "recall_at_approval": r["recall_bads_declined"],
                     "bad_rate_approved": r["bad_rate_approved"]})
    return pd.DataFrame(rows)


def _plots(out, y, preds: dict, cal: dict):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for (name, pr), col in zip(preds.items(), [ORANGE, BLUE], strict=True):
        fpr, tpr, _ = roc_curve(y, pr)
        axes[0].plot(fpr, tpr, color=col, label=f"{name}  AUC {roc_auc_score(y, pr):.3f}")
        prec, rec, _ = precision_recall_curve(y, pr)
        axes[1].plot(rec, prec, color=col, label=name)
        c = pd.DataFrame(cal[name])
        axes[2].plot(c.mean_pred, c.observed, marker="o", ms=5, color=col, label=name)
    axes[0].plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    axes[0].set(title="ROC curve (test)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].axhline(y.mean(), color=INK2, lw=1, ls="--")
    axes[1].set(title="Precision-recall (test)", xlabel="Recall", ylabel="Precision")
    lim = max(axes[2].get_xlim()[1], axes[2].get_ylim()[1])
    axes[2].plot([0, lim], [0, lim], color=INK2, lw=1, ls="--")
    axes[2].set(title="Calibration, 10 equal-size bins (test)", xlabel="Mean predicted PD",
                ylabel="Observed default rate")
    for a in axes:
        a.legend(loc="lower right" if a is axes[0] else "upper right" if a is axes[1] else "upper left")
    save(fig, out / "roc_pr_calibration.png")


def _segment_plot(out, seg: pd.DataFrame):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, (s, title) in zip(axes, SEGMENTS.items(), strict=True):
        d = seg[seg.segment == s]
        x = np.arange(len(d))
        ax.bar(x - 0.2, d.default_rate, 0.38, color=ORANGE, label="Observed default rate")
        ax.bar(x + 0.2, d.mean_pred, 0.38, color=BLUE, label="Mean predicted PD")
        ax.set_xticks(x, [f"{lv}\nAUC {auc:.2f}" for lv, auc in zip(d.level, d.roc_auc, strict=True)],
                      fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    axes[0].set_ylabel("Rate")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
    save(fig, out / "segments.png")


def _shap(out, pipe, X: pd.DataFrame, pred: pd.Series, threshold: float, seed: int) -> dict:
    align, model = pipe.named_steps["align"], pipe.named_steps["model"]
    sample = X.sample(5000, random_state=seed) if len(X) > 5000 else X
    Xa = align.transform(sample)
    explainer = shap.TreeExplainer(model)
    sv = explainer(Xa)
    vals = sv.values if sv.values.ndim == 2 else sv.values[..., 1]
    imp = pd.Series(np.abs(vals).mean(0), index=Xa.columns).sort_values(ascending=False)
    style()
    top = imp.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.index, top.values, color=BLUE, height=0.6)
    ax.set(title="Global importance: mean |SHAP| (log-odds)", xlabel="mean |SHAP value|")
    ax.grid(axis="y", visible=False)
    save(fig, out / "shap_global.png")
    plt.figure()
    shap.plots.beeswarm(shap.Explanation(vals, sv.base_values if np.ndim(sv.base_values) == 1 else sv.base_values[:, 1],
                                         data=Xa.to_numpy(), feature_names=list(Xa.columns)),
                        max_display=15, show=False)
    plt.gcf().set_size_inches(8, 6)
    save(plt.gcf(), out / "shap_beeswarm.png")

    # per-applicant explanations: highest risk, borderline (closest to cut-off), lowest risk
    picks = {"high_risk": pred.idxmax(), "borderline": (pred - threshold).abs().idxmin(), "low_risk": pred.idxmin()}
    expl = {}
    for label, idx in picks.items():
        xa = align.transform(X.loc[[idx]])
        e = explainer(xa)
        v = e.values[0] if e.values.ndim == 2 else e.values[0, :, 1]
        base = float(np.ravel(e.base_values)[0])
        contrib = pd.Series(v, index=xa.columns).sort_values(key=np.abs, ascending=False)
        expl[label] = {
            "row_index": int(idx), "pd": float(pred.loc[idx]), "decision": "decline" if pred.loc[idx] > threshold else "approve",
            "base_log_odds": base,
            "top_factors": [{"feature": f, "value": None if pd.isna(xa[f].iloc[0]) else str(xa[f].iloc[0]),
                             "shap": round(float(s), 4), "direction": "raises risk" if s > 0 else "lowers risk"}
                            for f, s in contrib.head(6).items()]}
        plt.figure()
        shap.plots.waterfall(shap.Explanation(v, base, data=xa.iloc[0].to_numpy(), feature_names=list(xa.columns)),
                             max_display=10, show=False)
        plt.gcf().set_size_inches(8, 5)
        save(plt.gcf(), out / f"shap_applicant_{label}.png")
    return {"global_top20": imp.head(20).round(5).to_dict(), "applicants": expl}


def evaluate(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    out = p(cfg, "reports", "model")
    pipe, uri = load_champion(cfg)
    feats, cats, _ = model_features(cfg)
    splits = labelled_splits(load_features(cfg), cfg)
    test, train = splits["test"].reset_index(drop=True), splits["train"]
    X, y = prepare_X(test, feats, cats), test["TARGET"].astype(int)
    tr = read_json(out / "training_results.json")
    # the registered champion (not necessarily the latest run) defines model type and cut-off
    champ = "lightgbm" if "align" in pipe.named_steps else "logreg"
    thr = float(mlflow.models.get_model_info(uri).metadata["approval_threshold"])
    tr["registered_version"] = tr.get("champion_version", tr.get("registered_version"))
    pred = pd.Series(pipe.predict_proba(X)[:, 1], index=test.index)

    # baseline predictions for the comparison plots
    base_pipe = mlflow.sklearn.load_model(tr["logreg"]["model_uri"])
    preds = {"logreg": base_pipe.predict_proba(X)[:, 1], champ: pred.to_numpy()}
    cal = {k: calibration_table(y, v) for k, v in preds.items()}
    _plots(out, y.to_numpy(), preds, cal)

    # segments: income band from TRAIN quintile edges (no test statistics leak into the cut points)
    edges = np.quantile(train["amt_income_total"], [0.2, 0.4, 0.6, 0.8])
    labels = ["Q1 low", "Q2", "Q3", "Q4", "Q5 high"]
    seg_df = test.assign(income_band=pd.Categorical(
        np.array(labels)[np.searchsorted(edges, test["amt_income_total"], side="right")], categories=labels))
    seg = pd.concat([segment_table(seg_df, y, pred, s, thr) for s in SEGMENTS], ignore_index=True)
    seg.round(4).to_csv(out / "segments.csv", index=False)
    _segment_plot(out, seg)

    shap_res = _shap(out, pipe, X, pred, thr, cfg["seed"])
    results = {
        "champion": champ, "model_uri": uri, "registered_version": tr.get("registered_version"),
        "approval_threshold": thr,
        "test": {m: tr[m]["test"] for m in ("logreg", "lightgbm")},
        "val": {m: tr[m]["val"] for m in ("logreg", "lightgbm")},
        "calibration": cal, "segments": seg.round(4).to_dict("records"), "shap": shap_res,
    }
    write_json(results, out / "evaluation.json")
    _results_md(out, results)
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    with mlflow.start_run(run_id=tr[champ]["run_id"]):
        mlflow.log_artifacts(str(out), artifact_path="evaluation")
        mlflow.log_dict({"registry_features": [f["name"] for f in load_registry()["features"]]}, "registry.json")
    log.info("evaluation written to %s", out)
    return results


def _results_md(out, r: dict):
    rows = ["| Model | ROC-AUC | Gini | PR-AUC | KS | Recall @ 80% approval | Bad rate approved | Brier | ECE |",
            "|---|---|---|---|---|---|---|---|---|"]
    for m, t in r["test"].items():
        rows.append(f"| {m}{' (champion)' if m == r['champion'] else ''} | {t['roc_auc']:.4f} | {t['gini']:.4f} | "
                    f"{t['pr_auc']:.4f} | {t['ks']:.4f} | {t['recall_at_approval']:.1%} | {t['bad_rate_approved']:.2%} | "
                    f"{t['brier']:.4f} | {t['ece']:.4f} |")
    seg = pd.DataFrame(r["segments"])
    srows = ["| Segment | Level | n | Default rate | Mean PD | ROC-AUC | Approval rate | Recall @ cut-off |", "|---|---|---|---|---|---|---|---|"]
    for s in seg.itertuples():
        srows.append(f"| {s.segment} | {s.level} | {s.n:,} | {s.default_rate:.2%} | {s.mean_pred:.2%} | {s.roc_auc:.3f} | "
                     f"{s.approval_rate:.1%} | {s.recall_at_approval:.1%} |")
    (out / "results.md").write_text("\n".join(["## Test-set results (46,090 applicants, base rate "
                                               f"{r['test']['lightgbm']['base_rate']:.2%})", "", *rows, "",
                                               "## Segments (champion, cut-off fixed on validation)", "", *srows, ""]),
                                    encoding="utf-8")


if __name__ == "__main__":
    evaluate()
