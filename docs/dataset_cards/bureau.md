# Dataset card: `bureau`

*Generated 2026-12-01 from `reports/validation/` by `crp.validation.cards`.*

## Description
Credits the applicant had with other institutions, as reported to the Credit Bureau, before the application.

## Facts
| | |
|---|---|
| Source file | `bureau.csv` (Kaggle: Home Credit Default Risk) |
| Rows | 1,716,428 |
| Columns | 17 |
| Grain | 1 row per external credit (SK_ID_BUREAU) |
| Keys | PK SK_ID_BUREAU, FK SK_ID_CURR -> application |
| Full-row duplicates | 0 |
| Columns > 50% null | 2 |
| Schema contract (pandera) | PASS |

## Time semantics
DAYS_CREDIT = days before application the credit was opened. DAYS_CREDIT_ENDDATE can be positive (planned end in the future, which is known at application). DAYS_CREDIT_UPDATE is when the record was last refreshed. 17 rows have it > 0, i.e. refreshed *after* the application (a point-in-time risk; see docs/leakage_report.md).

## Most-missing columns
| Column | Null % |
|---|---|
| AMT_ANNUITY | 71.47 |
| AMT_CREDIT_MAX_OVERDUE | 65.51 |
| DAYS_ENDDATE_FACT | 36.92 |
| AMT_CREDIT_SUM_LIMIT | 34.48 |
| AMT_CREDIT_SUM_DEBT | 15.01 |
| DAYS_CREDIT_ENDDATE | 6.15 |
| SK_ID_CURR | 0.00 |
| SK_ID_BUREAU | 0.00 |

## Key integrity
| Key | Parent | Orphan rate | Limit | Status |
|---|---|---|---|---|
| SK_ID_CURR | application_train + application_test | 0.00% | 0% | PASS |

## Caveats
- Snapshot columns (CREDIT_ACTIVE, AMT_CREDIT_SUM_DEBT) reflect the last update, not necessarily day 0.
- Mixed currencies (CREDIT_CURRENCY); amounts are used unconverted, as is common practice on this dataset.

## Personal data
Anonymised Kaggle competition data with numeric IDs only; no names, contact details or free text. Use is governed by the competition rules.
