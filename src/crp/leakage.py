"""Step 3 - automated leakage checks. Fails the pipeline when:

1. Target proxy  - a feature predicts the target 'too well' on its own (single-feature AUC or
   |Spearman corr| above the configured limit) and has not been reviewed + allow-listed.
2. Point-in-time - the saved feature set differs from a fresh point-in-time rebuild (e.g. a
   WHERE cutoff was removed from the SQL). We also rebuild *without* the cutoff and report,
   per feature, how many applicants would change: the exposure the cutoff protects against.
3. Split hygiene - any applicant id shared between train / val / test.
"""
from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from crp.config import load_config, p, write_json
from crp.features.build import compute_features, load_features
from crp.features.registry import feature_names, load_registry
from crp.split import labelled_splits, split_summary

log = logging.getLogger(__name__)


class LeakageError(RuntimeError):
    pass


# Raw-data scan: events dated on/after the application (day 0 / month 0).
POST_APPLICATION_SCANS = {
    "bureau: credit opened after application (DAYS_CREDIT > 0)": ("bureau", "DAYS_CREDIT > 0"),
    "bureau: record refreshed after application (DAYS_CREDIT_UPDATE > 0)": ("bureau", "DAYS_CREDIT_UPDATE > 0"),
    "bureau_balance: application month or later (MONTHS_BALANCE >= 0)": ("bureau_balance", "MONTHS_BALANCE >= 0"),
    "previous_application: decision on/after application (DAYS_DECISION >= 0)": ("previous_application", "DAYS_DECISION >= 0"),
    "previous_application: 365243 sentinel in DAYS_FIRST_DUE (reads as +1000 years)": ("previous_application", "DAYS_FIRST_DUE = 365243"),
    "installments: instalment due on/after application": ("installments_payments", "DAYS_INSTALMENT >= 0"),
    "installments: payment on/after application": ("installments_payments", "DAYS_ENTRY_PAYMENT >= 0"),
    "credit_card_balance: month >= 0": ("credit_card_balance", "MONTHS_BALANCE >= 0"),
    "pos_cash_balance: month >= 0": ("pos_cash_balance", "MONTHS_BALANCE >= 0"),
}


def single_feature_strength(df: pd.DataFrame, target: pd.Series, feats: list[str]) -> pd.DataFrame:
    rows = []
    for f in feats:
        x = df[f]
        if isinstance(x.dtype, pd.CategoricalDtype):
            # category -> in-sample default rate (optimistic on purpose: we want to flag)
            x = target.groupby(x, observed=True).transform("mean")
        m = x.notna()
        if m.sum() < 100 or x[m].nunique() < 2:
            rows.append((f, np.nan, np.nan, float(1 - m.mean())))
            continue
        auc = roc_auc_score(target[m], x[m])
        corr = pd.Series(x[m].astype(float)).corr(target[m].astype(float), method="spearman")
        rows.append((f, max(auc, 1 - auc), abs(corr), float(1 - m.mean())))
    return pd.DataFrame(rows, columns=["feature", "auc", "abs_spearman", "null_rate"]).set_index("feature")


def scan_post_application(cfg: dict) -> dict:
    con = duckdb.connect()
    out = {}
    for label, (table, cond) in POST_APPLICATION_SCANS.items():
        src = (p(cfg, "interim") / f"{table}.parquet").as_posix()
        out[label] = int(con.sql(f"SELECT count_if({cond}) FROM '{src}'").fetchall()[0][0])
    return out


def _diff_count(a: pd.Series, b: pd.Series) -> int:
    if isinstance(a.dtype, pd.CategoricalDtype):
        # NaN != NaN, so compare with an explicit missing token (pandas 3 keeps NaN in astype(str))
        a, b = a.astype(object).fillna("<NA>"), b.astype(object).fillna("<NA>")
        return int((a.to_numpy() != b.to_numpy()).sum())
    a, b = a.astype(float).to_numpy(), b.astype(float).to_numpy()
    same = np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
    return int((~same).sum())


def point_in_time_check(cfg: dict, built: pd.DataFrame, feats: list[str]) -> dict:
    strict = compute_features(cfg, point_in_time=True).set_index("SK_ID_CURR").loc[built.SK_ID_CURR]
    naive = compute_features(cfg, point_in_time=False).set_index("SK_ID_CURR").loc[built.SK_ID_CURR]
    b = built.set_index("SK_ID_CURR")
    res = {}
    for f in feats:
        res[f] = {"built_vs_pit_rebuild_diff": _diff_count(b[f], strict[f]),
                  "applicants_changed_without_cutoff": _diff_count(strict[f], naive[f])}
    return res


def run_leakage_checks(cfg: dict | None = None, raise_on_fail: bool = True) -> dict:
    cfg = cfg or load_config()
    lc = cfg["leakage"]
    allow = lc.get("reviewed_allowlist") or {}
    reg = load_registry()
    feats = feature_names(reg)
    built = load_features(cfg)
    splits = labelled_splits(built, cfg)
    tr = splits["train"]

    strength = single_feature_strength(tr, tr["TARGET"], feats)
    flagged = strength[(strength.auc > lc["max_single_feature_auc"]) |
                       (strength.abs_spearman > lc["max_abs_target_corr"])]
    unreviewed = [f for f in flagged.index if f not in allow]

    pit = point_in_time_check(cfg, built, feats)
    pit_violations = [f for f, v in pit.items() if v["built_vs_pit_rebuild_diff"] > 0]
    exposure = {f: v["applicants_changed_without_cutoff"] for f, v in pit.items()
                if v["applicants_changed_without_cutoff"] > 0}

    ss = split_summary(splits)
    overlap = sum(ss["id_overlap"].values())

    report = {
        "split": ss,
        "target_proxy": {
            "thresholds": {"auc": lc["max_single_feature_auc"], "abs_spearman": lc["max_abs_target_corr"]},
            "flagged": {f: {**flagged.loc[f].round(4).to_dict(),
                            "status": "reviewed: " + allow[f] if f in allow else "UNREVIEWED"}
                        for f in flagged.index},
            "top10_by_auc": strength.sort_values("auc", ascending=False).head(10).round(4).to_dict("index"),
        },
        "point_in_time": {
            "violations": pit_violations,
            "exposure_applicants_changed_without_cutoff": dict(sorted(exposure.items(), key=lambda kv: -kv[1])),
            "raw_post_application_rows": scan_post_application(cfg),
        },
    }
    report["passed"] = not unreviewed and not pit_violations and overlap == 0
    out = p(cfg, "reports", "leakage")
    write_json(report, out / "leakage_report.json")
    strength.round(4).sort_values("auc", ascending=False).to_csv(out / "single_feature_strength.csv")
    log.info("leakage: flagged=%s unreviewed=%s pit_violations=%s overlap=%d", list(flagged.index),
             unreviewed, pit_violations, overlap)
    if not report["passed"] and raise_on_fail:
        raise LeakageError(f"leakage checks failed: unreviewed={unreviewed} pit={pit_violations} overlap={overlap}")
    return report


if __name__ == "__main__":
    run_leakage_checks()
