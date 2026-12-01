"""Step 6 - monitoring: feature drift, prediction drift and data quality with Evidently, plus
PSI / missing-rate checks against configured alert thresholds.

Reference = the held-out test split scored by the champion. Batches compared to it:
  * control_val              - validation split; same population, should raise no alerts
  * kaggle_application_test  - Kaggle's unlabelled applicants: a real 'later batch'
  * simulated_shift          - validation split with injected drift (income inflation, more
                               missing external scores, product-mix shift, more enquiries)
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset, DataSummaryPreset
from sklearn.metrics import roc_auc_score

from crp.config import ensure_dir, load_config, p, write_json
from crp.features.build import load_features
from crp.models.train import load_champion, model_features, prepare_X
from crp.split import labelled_splits
from crp.viz import BLUE, CRITICAL, INK2, WARNING, save, style

log = logging.getLogger(__name__)
LEVELS = {"OK": 0, "WARN": 1, "ALERT": 2}


# ---------------------------------------------------------------- statistics
def psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Population Stability Index. Numeric: reference-quantile bins; categorical: levels.
    Missing values are their own bin, so a jump in missingness shows up as drift."""
    eps = 1e-4
    if isinstance(ref.dtype, pd.CategoricalDtype) or ref.dtype == object:
        r, c = ref.astype(object).fillna("<NA>"), cur.astype(object).fillna("<NA>")
        levels = sorted(set(r) | set(c), key=str)
        rp = r.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
        cp = c.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    else:
        r, c = ref.astype(float), cur.astype(float)
        edges = np.unique(np.nanquantile(r, np.linspace(0, 1, bins + 1))[1:-1])

        def dist(x):
            x = x.to_numpy()
            nan = np.isnan(x)
            counts = np.bincount(np.searchsorted(edges, x[~nan], side="right"), minlength=len(edges) + 1)
            return np.append(counts, nan.sum()) / len(x)
        rp, cp = dist(r), dist(c)
    rp, cp = np.clip(rp, eps, None), np.clip(cp, eps, None)
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def simulate_shift(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Inject plausible drift, keeping derived features consistent with their inputs."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    # 1) 25% nominal income inflation -> every income-based ratio moves
    d["amt_income_total"] *= 1.25
    for col in ("credit_income_ratio", "annuity_income_ratio", "income_per_family_member", "bureau_debt_income_ratio"):
        d[col] = d[col] / 1.25 if col != "income_per_family_member" else d[col] * 1.25
    # 2) external score 3 outage: 25% more applicants arrive without it
    d.loc[rng.random(len(d)) < 0.25, "ext_source_3"] = np.nan
    ext = d[["ext_source_1", "ext_source_2", "ext_source_3"]]
    d["ext_source_mean"], d["ext_source_min"] = ext.mean(axis=1), ext.min(axis=1)
    # 3) product mix: 20% of cash-loan applications become revolving
    flip = (d["contract_type"] == "Cash loans") & (rng.random(len(d)) < 0.20)
    d.loc[flip, "contract_type"] = "Revolving loans"
    # 4) credit-hungry applicants: +2 bureau enquiries for 30%
    d.loc[rng.random(len(d)) < 0.30, "bureau_enquiries_year"] += 2
    return d


# ---------------------------------------------------------------- reports
def _evidently(ref: pd.DataFrame, cur: pd.DataFrame, cats: list[str], nums: list[str], out: Path) -> dict:
    dd = DataDefinition(numerical_columns=[*nums, "prediction"], categorical_columns=cats)
    r_ds, c_ds = Dataset.from_pandas(ref, data_definition=dd), Dataset.from_pandas(cur, data_definition=dd)
    drift = Report([DataDriftPreset(), ValueDrift(column="prediction")]).run(c_ds, r_ds)
    drift.save_html(str(out / "drift_report.html"))
    quality = Report([DataSummaryPreset()]).run(c_ds, r_ds)
    quality.save_html(str(out / "data_quality_report.html"))
    res = {"drifted_columns": {}, "prediction_drift": None}
    for m in drift.dict()["metrics"]:
        name = m["metric_name"]
        if name.startswith("DriftedColumnsCount"):
            res["drift_share"], res["drifted_count"] = m["value"]["share"], int(m["value"]["count"])
        elif name.startswith("ValueDrift(column="):
            col = name.split("column=")[1].split(",")[0]
            method = name.split("method=")[1].split(",")[0]
            thr = float(name.split("threshold=")[1].rstrip(")"))
            val = float(m["value"])
            drifted = val < thr if "p_value" in method else val >= thr
            entry = {"method": method, "value": round(val, 5), "threshold": thr, "drifted": bool(drifted)}
            if col == "prediction":
                res["prediction_drift"] = entry
            else:
                res["drifted_columns"][col] = entry
    return res


def _status(v: float, warn: float, alert: float) -> str:
    return "ALERT" if v >= alert else "WARN" if v >= warn else "OK"


def compare(ref: pd.DataFrame, cur: pd.DataFrame, cats, nums, cfg, out: Path) -> dict:
    mc = cfg["monitoring"]
    feats = [*cats, *nums]
    ev = _evidently(ref, cur, cats, nums, out)
    psis = {f: psi(ref[f], cur[f]) for f in feats}
    pred_psi = psi(ref["prediction"], cur["prediction"])
    miss = {f: float(cur[f].isna().mean() - ref[f].isna().mean()) for f in feats}
    alerts = []
    for f, v in sorted(psis.items(), key=lambda kv: -kv[1]):
        s = _status(v, mc["psi_warn"], mc["psi_alert"])
        if s != "OK":
            alerts.append({"level": s, "check": "feature_psi", "feature": f, "value": round(v, 4)})
    for f, v in miss.items():
        if v >= mc["missing_rate_increase_alert"]:
            alerts.append({"level": "ALERT", "check": "missing_rate_increase", "feature": f, "value": round(v, 4)})
    if ev["drift_share"] >= mc["drift_share_alert"]:
        alerts.append({"level": "ALERT", "check": "evidently_drift_share", "value": round(ev["drift_share"], 4)})
    if pred_psi >= mc["prediction_psi_alert"]:
        alerts.append({"level": "ALERT", "check": "prediction_psi", "value": round(pred_psi, 4)})
    elif pred_psi >= mc["psi_warn"]:
        alerts.append({"level": "WARN", "check": "prediction_psi", "value": round(pred_psi, 4)})
    status = max((a["level"] for a in alerts), key=LEVELS.get, default="OK")
    return {"status": status, "rows": len(cur), "mean_pred_ref": float(ref.prediction.mean()),
            "mean_pred_cur": float(cur.prediction.mean()), "prediction_psi": round(pred_psi, 4),
            "evidently": {"drift_share": round(ev["drift_share"], 4), "drifted_count": ev["drifted_count"],
                          "prediction_drift": ev["prediction_drift"],
                          "drifted_features": sorted(c for c, e in ev["drifted_columns"].items() if e["drifted"])},
            "top_psi": dict(sorted(((f, round(v, 4)) for f, v in psis.items()), key=lambda kv: -kv[1])[:10]),
            "alerts": alerts, "n_alerts": sum(a["level"] == "ALERT" for a in alerts),
            "n_warnings": sum(a["level"] == "WARN" for a in alerts)}


def _psi_chart(results: dict, cfg: dict, path: Path):
    style()
    mc = cfg["monitoring"]
    fig, axes = plt.subplots(1, len(results), figsize=(6.2 * len(results), 4.6), sharex=True)
    fig.subplots_adjust(wspace=0.85)
    for ax, (name, r) in zip(np.atleast_1d(axes), results.items(), strict=True):
        top = dict(list(r["top_psi"].items())[:10])
        top = {"PREDICTION": r["prediction_psi"], **top}
        labels, vals = list(top)[::-1], list(top.values())[::-1]
        colors = [CRITICAL if v >= mc["psi_alert"] else WARNING if v >= mc["psi_warn"] else BLUE for v in vals]
        ax.barh(labels, vals, color=colors, height=0.6)
        ax.axvline(mc["psi_warn"], color=INK2, lw=1, ls=":")
        ax.axvline(mc["psi_alert"], color=INK2, lw=1, ls="--")
        ax.set_title(f"{name}\nstatus: {r['status']} · {r['n_alerts']} alerts · {r['n_warnings']} warnings", fontsize=10)
        ax.set_xlabel("PSI vs reference (dotted = warn, dashed = alert)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
    save(fig, path)


def _screenshot(html: Path, png: Path) -> bool:
    """Best-effort real screenshot of the Evidently HTML with headless Edge/Chrome."""
    for exe in (shutil.which("msedge"), r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                shutil.which("google-chrome"), shutil.which("chromium")):
        if exe and Path(exe).exists():
            try:
                subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                                "--window-size=1400,1800", "--virtual-time-budget=15000",
                                f"--screenshot={png}", html.resolve().as_uri()],
                               check=True, timeout=120, capture_output=True)
                return png.exists()
            except Exception as e:  # noqa: BLE001
                log.warning("screenshot failed: %s", e)
    return False


def run_monitoring(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    pipe, uri = load_champion(cfg)
    feats, cats, nums = model_features(cfg)
    allf = load_features(cfg)
    splits = labelled_splits(allf, cfg)

    def scored(df):
        X = prepare_X(df, feats, cats)
        return X.assign(prediction=pipe.predict_proba(X)[:, 1])

    ref = scored(splits["test"])
    batches = {"control_val": splits["val"],
               "kaggle_application_test": allf[allf.dataset == "test"],
               "simulated_shift": simulate_shift(splits["val"], cfg["seed"])}
    mdir = ensure_dir(p(cfg, "monitoring"))
    ref.to_parquet(mdir / "reference.parquet", index=False)
    rep = p(cfg, "reports", "monitoring")
    results = {}
    for name, df in batches.items():
        cur = scored(df)
        cur.to_parquet(mdir / f"current_{name}.parquet", index=False)
        res = compare(ref, cur, cats, nums, cfg, ensure_dir(rep / name))
        if "TARGET" in df and df["TARGET"].notna().all():
            res["roc_auc_on_batch"] = round(float(roc_auc_score(df["TARGET"].astype(int), cur["prediction"])), 4)
        results[name] = res
        write_json(res, rep / name / "summary.json")
        log.info("%-24s status=%-5s drift_share=%.2f pred_psi=%.3f alerts=%d", name, res["status"],
                 res["evidently"]["drift_share"], res["prediction_psi"], res["n_alerts"])
    _psi_chart(results, cfg, rep / "psi_overview.png")
    shots = {n: _screenshot(rep / n / "drift_report.html", rep / n / "evidently_drift.png") for n in results}
    summary = {"model_uri": uri, "reference_rows": len(ref), "thresholds": cfg["monitoring"],
               "batches": {n: {k: r[k] for k in ("status", "rows", "prediction_psi", "n_alerts", "n_warnings",
                                                 "mean_pred_ref", "mean_pred_cur")} |
                           {"drift_share": r["evidently"]["drift_share"], "screenshot": shots[n],
                            "roc_auc_on_batch": r.get("roc_auc_on_batch")} for n, r in results.items()}}
    write_json(summary, rep / "monitoring_summary.json")
    return summary


if __name__ == "__main__":
    run_monitoring()
