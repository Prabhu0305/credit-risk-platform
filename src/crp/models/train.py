"""Step 4 - train the logistic-regression baseline and LightGBM, log every run to MLflow
(params, metrics, feature version, data hash, git sha), and register the best model by
*validation* ROC-AUC in the MLflow Model Registry under the alias `champion`.
"""
from __future__ import annotations

import logging
import os
import tempfile
import time
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from crp.config import ROOT, load_config, p, read_json, set_seed, write_json
from crp.features.build import load_features
from crp.features.registry import feature_names, load_registry
from crp.models.metrics import all_metrics, approval_threshold
from crp.models.transformers import CategoryAligner, ToObject, Winsorizer
from crp.split import labelled_splits

log = logging.getLogger(__name__)
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")


def model_features(cfg: dict) -> tuple[list[str], list[str], list[str]]:
    reg = load_registry()
    excluded = set(cfg["model"]["excluded_features"])
    cats = [f for f in feature_names(reg, "categorical") if f not in excluded]
    nums = [f for f in feature_names(reg, "numeric") if f not in excluded]
    return cats + nums, cats, nums


def prepare_X(df: pd.DataFrame, feats: list[str], cats: list[str]) -> pd.DataFrame:
    """Model input frame: registry features only, numerics as float64 (count features can be
    NULL, so integer dtypes would break the MLflow signature at serving time)."""
    X = df.reindex(columns=feats).copy()
    nums = [f for f in feats if f not in cats]
    X[nums] = X[nums].apply(pd.to_numeric, errors="coerce").astype("float64")
    return X


def make_logreg(cfg, cats, nums) -> Pipeline:
    c = cfg["model"]["logreg"]
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("clip", Winsorizer(0.01, 0.99)), ("scale", StandardScaler())]), nums),
        ("cat", Pipeline([("obj", ToObject()),
                          ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200,
                                                sparse_output=False))]), cats),
    ])
    return Pipeline([("pre", pre), ("model", LogisticRegression(C=c["C"], max_iter=c["max_iter"]))])


def make_lgbm(cfg, cats) -> Pipeline:
    c = {k: v for k, v in cfg["model"]["lightgbm"].items() if k != "early_stopping_rounds"}
    return Pipeline([("align", CategoryAligner(cats)),
                     ("model", lgb.LGBMClassifier(**c, random_state=cfg["seed"], n_jobs=-1, verbose=-1))])


TRUSTED_PREFIXES = ("crp.models.transformers.", "lightgbm.", "sklearn.", "numpy.", "collections.")


def trusted_types(pipe) -> list[str]:
    """skops (MLflow's safe sklearn format) refuses unknown classes. Trust only an explicit
    allowlist of module prefixes; anything else is a hard error rather than silently pickled."""
    from skops.io import dumps, get_untrusted_types
    types = get_untrusted_types(data=dumps(pipe))
    if bad := [t for t in types if not t.startswith(TRUSTED_PREFIXES)]:
        raise TypeError(f"model contains types outside the allowlist: {bad}")
    return types


def _lineage(cfg: dict) -> dict:
    fv = cfg["features"]["version"]
    fm = read_json(p(cfg, "features", f"v{fv}", "manifest.json"))
    return {"feature_version": fv, "data_hash": fm["data_hash"], "registry_sha256": fm["registry_sha256"],
            "features_sha256": fm["features_sha256"], "git_sha": fm["git_sha"]}


def _fit(name: str, pipe: Pipeline, splits, feats, cfg):
    Xtr, ytr = splits["train"]["X"], splits["train"]["TARGET"]
    Xva, yva = splits["val"]["X"], splits["val"]["TARGET"]
    if name == "lightgbm":
        align = pipe.named_steps["align"].fit(Xtr)
        pipe.fit(Xtr, ytr, model__eval_set=[(align.transform(Xva), yva)], model__eval_metric="auc",
                 model__callbacks=[lgb.early_stopping(cfg["model"]["lightgbm"]["early_stopping_rounds"],
                                                      verbose=False)])
        return pipe, {"best_iteration": int(pipe.named_steps["model"].best_iteration_)}
    pipe.fit(Xtr, ytr)
    return pipe, {}


def train_all(cfg: dict | None = None, register: bool = True) -> dict:
    cfg = cfg or load_config()
    set_seed(cfg["seed"])
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    feats, cats, nums = model_features(cfg)
    splits = {k: {"X": prepare_X(v, feats, cats), "TARGET": v["TARGET"].astype(int)}
              for k, v in labelled_splits(load_features(cfg), cfg).items()}
    lineage = _lineage(cfg)
    ar = cfg["model"]["approval_rate"]
    results = {}
    for name, pipe in [("logreg", make_logreg(cfg, cats, nums)), ("lightgbm", make_lgbm(cfg, cats))]:
        with mlflow.start_run(run_name=name) as run:
            t = time.time()
            pipe, extra = _fit(name, pipe, splits, feats, cfg)
            fit_s = time.time() - t
            pv = pipe.predict_proba(splits["val"]["X"])[:, 1]
            pt = pipe.predict_proba(splits["test"]["X"])[:, 1]
            thr = approval_threshold(pv, ar)          # cut-off fixed on validation, applied to test
            m_val = all_metrics(splits["val"]["TARGET"], pv, ar)
            m_test = all_metrics(splits["test"]["TARGET"], pt, ar, threshold=thr)
            params = {"model": name, "n_features": len(feats), "approval_rate": ar, "seed": cfg["seed"],
                      "split_strategy": cfg["split"]["strategy"], **extra,
                      **{f"{name}.{k}": v for k, v in cfg["model"][name].items()}}
            mlflow.log_params(params)
            mlflow.set_tags({**lineage, "stage": "candidate"})
            mlflow.log_metrics({f"val_{k}": v for k, v in m_val.items()} |
                               {f"test_{k}": v for k, v in m_test.items()} |
                               {"fit_seconds": fit_s, "approval_threshold": thr})
            with tempfile.TemporaryDirectory() as d:
                Path(d, "features.txt").write_text("\n".join(feats))
                mlflow.log_artifact(str(Path(d, "features.txt")))
            X_ex = splits["val"]["X"].head(5)
            info = mlflow.sklearn.log_model(
                pipe, name="model", signature=infer_signature(X_ex, pipe.predict_proba(X_ex)[:, 1]),
                input_example=X_ex, code_paths=[str(ROOT / "src" / "crp")],
                skops_trusted_types=trusted_types(pipe),
                metadata={"approval_threshold": thr, **lineage})
            results[name] = {"run_id": run.info.run_id, "model_uri": info.model_uri, "val": m_val,
                             "test": m_test, "approval_threshold": thr, "fit_seconds": round(fit_s, 1), **extra}
            log.info("%-8s val AUC %.4f | test AUC %.4f KS %.3f PR-AUC %.3f (%.0fs)", name, m_val["roc_auc"],
                     m_test["roc_auc"], m_test["ks"], m_test["pr_auc"], fit_s)

    best = max(results, key=lambda k: results[k]["val"]["roc_auc"])
    results["champion"] = best
    if register:
        results.update(register_and_promote(cfg, results[best]))
    write_json({k: v for k, v in results.items()}, p(cfg, "reports", "model", "training_results.json"))
    return results


def register_and_promote(cfg: dict, cand: dict) -> dict:
    """Champion/challenger gate. Every candidate is registered (audit trail); the alias moves
    only if the challenger beats the current champion's validation ROC-AUC by
    `model.promotion_min_delta`. Selection never looks at the test split."""
    name, alias = cfg["mlflow"]["registered_model"], cfg["mlflow"]["champion_alias"]
    client = MlflowClient()
    current_auc, current_v = None, None
    try:
        cur = client.get_model_version_by_alias(name, alias)
        current_v = int(cur.version)
        current_auc = client.get_run(cur.run_id).data.metrics.get("val_roc_auc")
    except Exception:  # noqa: BLE001 - no champion yet
        pass
    mv = mlflow.register_model(cand["model_uri"], name)
    client.set_model_version_tag(name, mv.version, "val_roc_auc", f"{cand['val']['roc_auc']:.6f}")
    delta = cfg["model"].get("promotion_min_delta", 0.0)
    promote = current_auc is None or cand["val"]["roc_auc"] > current_auc + delta
    if promote:
        client.set_registered_model_alias(name, alias, mv.version)
        client.set_tag(cand["run_id"], "stage", "champion")
        log.info("registered v%s and promoted to @%s (val AUC %.4f vs %s)", mv.version, alias,
                 cand["val"]["roc_auc"], f"{current_auc:.4f}" if current_auc else "none")
    else:
        client.set_tag(cand["run_id"], "stage", "challenger-rejected")
        log.info("registered v%s; NOT promoted: val AUC %.4f does not beat champion v%s (%.4f + %.4f)",
                 mv.version, cand["val"]["roc_auc"], current_v, current_auc, delta)
    return {"registered_version": int(mv.version), "promoted": promote,
            "champion_version": int(mv.version) if promote else current_v}


def load_champion(cfg: dict):
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    uri = f"models:/{cfg['mlflow']['registered_model']}@{cfg['mlflow']['champion_alias']}"
    return mlflow.sklearn.load_model(uri), uri


if __name__ == "__main__":
    np.seterr(all="ignore")
    pd.set_option("mode.copy_on_write", True)
    train_all()
