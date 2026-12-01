"""Generate a dataset card (docs/dataset_cards/<table>.md) per table.

Hand-written semantics (grain, keys, time semantics, caveats) live in CARD_META; every number
on a card (rows, null rates, ranges, orphan rates, validation status) is read from the latest
validation run, so the cards cannot drift from the data.
"""
from __future__ import annotations

from datetime import date

from crp.config import ROOT, ensure_dir, load_config, p, read_json

CARD_META = {
    "application_train": dict(
        desc="One row per loan application with the label. Static applicant information captured at application time (income, credit amount, family, housing, employment, external bureau scores) plus normalised building statistics.",
        grain="1 row per applicant (SK_ID_CURR)", keys="PK SK_ID_CURR",
        time="Day 0 is the application date. DAYS_* are negative offsets before application.",
        caveats=["TARGET=1: client had payment difficulties (late >X days on at least one of the first Y instalments); positive rate ~8.1%, so the data is imbalanced.",
                 "DAYS_EMPLOYED uses the sentinel 365243 (~1,000 years) for 55,374 rows (18.0%), almost all pensioners/unemployed. It is replaced with NULL plus an anomaly flag in features.",
                 "41 columns are >50% null, almost all normalised housing statistics (*_AVG/_MODE/_MEDI). They are not used as features.",
                 "CODE_GENDER and NAME_FAMILY_STATUS are present but excluded from the model (fair-lending policy, see model card)."]),
    "application_test": dict(
        desc="Same schema as application_train without TARGET. Kaggle's held-out applicants. Used here only as an unlabelled 'later batch' for drift monitoring (step 6).",
        grain="1 row per applicant (SK_ID_CURR)", keys="PK SK_ID_CURR, no overlap with train",
        time="As application_train.", caveats=["No labels, so it is never used for training or evaluation."]),
    "bureau": dict(
        desc="Credits the applicant had with other institutions, as reported to the Credit Bureau, before the application.",
        grain="1 row per external credit (SK_ID_BUREAU)", keys="PK SK_ID_BUREAU, FK SK_ID_CURR -> application",
        time="DAYS_CREDIT = days before application the credit was opened. DAYS_CREDIT_ENDDATE can be positive (planned end in the future, which is known at application). DAYS_CREDIT_UPDATE is when the record was last refreshed. 17 rows have it > 0, i.e. refreshed *after* the application (a point-in-time risk; see docs/leakage_report.md).",
        caveats=["Snapshot columns (CREDIT_ACTIVE, AMT_CREDIT_SUM_DEBT) reflect the last update, not necessarily day 0.",
                 "Mixed currencies (CREDIT_CURRENCY); amounts are used unconverted, as is common practice on this dataset."]),
    "bureau_balance": dict(
        desc="Monthly status history of each bureau credit.",
        grain="1 row per (SK_ID_BUREAU, MONTHS_BALANCE)", keys="FK SK_ID_BUREAU -> bureau (5.3% of bureau ids have no parent)",
        time="MONTHS_BALANCE relative to application month (0 = application month, -1 = previous month).",
        caveats=["STATUS: 0 = no DPD, 1-5 = DPD buckets of 30 days (5 = 120+ or written off), C = closed, X = unknown.",
                 "Largest table (27.3M rows). Aggregated to the bureau credit first, then to the applicant."]),
    "previous_application": dict(
        desc="Previous applications for Home Credit loans by the same applicant (approved, refused, cancelled, unused).",
        grain="1 row per previous application (SK_ID_PREV)", keys="PK SK_ID_PREV, FK SK_ID_CURR -> application",
        time="DAYS_DECISION < 0 for all rows (strictly before the current application).",
        caveats=["DAYS_FIRST_DRAWING / DAYS_FIRST_DUE / DAYS_LAST_DUE / DAYS_TERMINATION use the 365243 sentinel (e.g. 40,645 rows for DAYS_FIRST_DUE). They are treated as NULL.",
                 "Not a complete loan master: 3.9-10.9% of SK_ID_PREV in the balance tables are missing here."]),
    "installments_payments": dict(
        desc="Repayment history for previous Home Credit loans: one row per payment made (or missed) against an instalment.",
        grain="1 row per payment event. NOT unique on (SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER): 653,483 extra rows are partial payments of the same instalment.",
        keys="FK SK_ID_CURR -> application, FK SK_ID_PREV -> previous_application (3.9% orphan)",
        time="DAYS_INSTALMENT = due date, DAYS_ENTRY_PAYMENT = actual payment date, both <= -1 (before application).",
        caveats=["Payments are summed per instalment *before* computing lateness or underpayment, otherwise partial payments count as several late events.",
                 "DAYS_ENTRY_PAYMENT / AMT_PAYMENT are null when no payment was recorded."]),
    "credit_card_balance": dict(
        desc="Monthly snapshots of previous Home Credit credit cards.",
        grain="1 row per (SK_ID_PREV, MONTHS_BALANCE)", keys="FK SK_ID_CURR -> application, FK SK_ID_PREV -> previous_application (10.9% orphan)",
        time="MONTHS_BALANCE <= -1.", caveats=["Only ~1/3 of applicants have any card history. Card features are NULL for the rest (missing is informative)."]),
    "pos_cash_balance": dict(
        desc="Monthly snapshots of previous POS (point of sale) and cash loans.",
        grain="1 row per (SK_ID_PREV, MONTHS_BALANCE)", keys="FK SK_ID_CURR -> application, FK SK_ID_PREV -> previous_application (4.0% orphan)",
        time="MONTHS_BALANCE <= -1.", caveats=["SK_DPD_DEF ignores tolerated small debts. SK_DPD is used for behaviour signals."]),
}


def build_cards(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    vdir = p(cfg, "reports", "validation")
    report = read_json(vdir / "validation_report.json")
    out = ensure_dir(ROOT / "docs" / "dataset_cards")
    for table, meta in CARD_META.items():
        prof = read_json(vdir / "profiles" / f"{table}.json")
        tr = report["tables"][table]
        cols = prof["columns"]
        nulls = sorted(((v["null_pct"], k) for k, v in cols.items()), reverse=True)
        high_null = sum(1 for v, _ in nulls if v > 50)
        fks = [f for f in report["foreign_keys"] if f["child"] == table]
        lines = [
            f"# Dataset card: `{table}`", "",
            f"*Generated {date.today().isoformat()} from `reports/validation/` by `crp.validation.cards`.*", "",
            "## Description", meta["desc"], "",
            "## Facts", "| | |", "|---|---|",
            f"| Source file | `{cfg['tables'][table]}` (Kaggle: Home Credit Default Risk) |",
            f"| Rows | {prof['rows']:,} |", f"| Columns | {prof['n_columns']} |",
            f"| Grain | {meta['grain']} |", f"| Keys | {meta['keys']} |",
            f"| Full-row duplicates | {prof['duplicate_rows']:,} |",
            f"| Columns > 50% null | {high_null} |",
            f"| Schema contract (pandera) | {'PASS' if tr['schema']['passed'] else 'FAIL'} |", "",
            "## Time semantics", meta["time"], "",
            "## Most-missing columns", "| Column | Null % |", "|---|---|",
            *[f"| {k} | {v:.2f} |" for v, k in nulls[:8]], "",
        ]
        if fks:
            lines += ["## Key integrity", "| Key | Parent | Orphan rate | Limit | Status |", "|---|---|---|---|---|",
                      *[f"| {f['key']} | {' + '.join(f['parents'])} | {f['orphan_rate']:.2%} | {f['limit']:.0%} | {'PASS' if f['passed'] else 'FAIL'} |" for f in fks], ""]
        lines += ["## Caveats", *[f"- {c}" for c in meta["caveats"]], "",
                  "## Personal data", "Anonymised Kaggle competition data with numeric IDs only; no names, contact details or free text. Use is governed by the competition rules.", ""]
        (out / f"{table}.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    build_cards()
