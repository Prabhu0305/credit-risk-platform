# Dataset card: `previous_application`

*Generated 2026-12-01 from `reports/validation/` by `crp.validation.cards`.*

## Description
Previous applications for Home Credit loans by the same applicant (approved, refused, cancelled, unused).

## Facts
| | |
|---|---|
| Source file | `previous_application.csv` (Kaggle: Home Credit Default Risk) |
| Rows | 1,670,214 |
| Columns | 37 |
| Grain | 1 row per previous application (SK_ID_PREV) |
| Keys | PK SK_ID_PREV, FK SK_ID_CURR -> application |
| Full-row duplicates | 0 |
| Columns > 50% null | 4 |
| Schema contract (pandera) | PASS |

## Time semantics
DAYS_DECISION < 0 for all rows (strictly before the current application).

## Most-missing columns
| Column | Null % |
|---|---|
| RATE_INTEREST_PRIVILEGED | 99.64 |
| RATE_INTEREST_PRIMARY | 99.64 |
| RATE_DOWN_PAYMENT | 53.64 |
| AMT_DOWN_PAYMENT | 53.64 |
| NAME_TYPE_SUITE | 49.12 |
| NFLAG_INSURED_ON_APPROVAL | 40.30 |
| DAYS_TERMINATION | 40.30 |
| DAYS_LAST_DUE_1ST_VERSION | 40.30 |

## Key integrity
| Key | Parent | Orphan rate | Limit | Status |
|---|---|---|---|---|
| SK_ID_CURR | application_train + application_test | 0.00% | 0% | PASS |

## Caveats
- DAYS_FIRST_DRAWING / DAYS_FIRST_DUE / DAYS_LAST_DUE / DAYS_TERMINATION use the 365243 sentinel (e.g. 40,645 rows for DAYS_FIRST_DUE). They are treated as NULL.
- Not a complete loan master: 3.9-10.9% of SK_ID_PREV in the balance tables are missing here.

## Personal data
Anonymised Kaggle competition data with numeric IDs only; no names, contact details or free text. Use is governed by the competition rules.
