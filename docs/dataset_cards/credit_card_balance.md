# Dataset card: `credit_card_balance`

*Generated 2026-12-01 from `reports/validation/` by `crp.validation.cards`.*

## Description
Monthly snapshots of previous Home Credit credit cards.

## Facts
| | |
|---|---|
| Source file | `credit_card_balance.csv` (Kaggle: Home Credit Default Risk) |
| Rows | 3,840,312 |
| Columns | 23 |
| Grain | 1 row per (SK_ID_PREV, MONTHS_BALANCE) |
| Keys | FK SK_ID_CURR -> application, FK SK_ID_PREV -> previous_application (10.9% orphan) |
| Full-row duplicates | 0 |
| Columns > 50% null | 0 |
| Schema contract (pandera) | PASS |

## Time semantics
MONTHS_BALANCE <= -1.

## Most-missing columns
| Column | Null % |
|---|---|
| AMT_PAYMENT_CURRENT | 20.00 |
| CNT_DRAWINGS_POS_CURRENT | 19.52 |
| CNT_DRAWINGS_OTHER_CURRENT | 19.52 |
| CNT_DRAWINGS_ATM_CURRENT | 19.52 |
| AMT_DRAWINGS_POS_CURRENT | 19.52 |
| AMT_DRAWINGS_OTHER_CURRENT | 19.52 |
| AMT_DRAWINGS_ATM_CURRENT | 19.52 |
| CNT_INSTALMENT_MATURE_CUM | 7.95 |

## Key integrity
| Key | Parent | Orphan rate | Limit | Status |
|---|---|---|---|---|
| SK_ID_CURR | application_train + application_test | 0.00% | 0% | PASS |
| SK_ID_PREV | previous_application | 10.90% | 15% | PASS |

## Caveats
- Only ~1/3 of applicants have any card history. Card features are NULL for the rest (missing is informative).

## Personal data
Anonymised Kaggle competition data with numeric IDs only; no names, contact details or free text. Use is governed by the competition rules.
