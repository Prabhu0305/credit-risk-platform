# Dataset card: `pos_cash_balance`

*Generated 2026-12-01 from `reports/validation/` by `crp.validation.cards`.*

## Description
Monthly snapshots of previous POS (point of sale) and cash loans.

## Facts
| | |
|---|---|
| Source file | `POS_CASH_balance.csv` (Kaggle: Home Credit Default Risk) |
| Rows | 10,001,358 |
| Columns | 8 |
| Grain | 1 row per (SK_ID_PREV, MONTHS_BALANCE) |
| Keys | FK SK_ID_CURR -> application, FK SK_ID_PREV -> previous_application (4.0% orphan) |
| Full-row duplicates | 0 |
| Columns > 50% null | 0 |
| Schema contract (pandera) | PASS |

## Time semantics
MONTHS_BALANCE <= -1.

## Most-missing columns
| Column | Null % |
|---|---|
| CNT_INSTALMENT_FUTURE | 0.26 |
| CNT_INSTALMENT | 0.26 |
| SK_ID_PREV | 0.00 |
| SK_ID_CURR | 0.00 |
| SK_DPD_DEF | 0.00 |
| SK_DPD | 0.00 |
| NAME_CONTRACT_STATUS | 0.00 |
| MONTHS_BALANCE | 0.00 |

## Key integrity
| Key | Parent | Orphan rate | Limit | Status |
|---|---|---|---|---|
| SK_ID_CURR | application_train + application_test | 0.00% | 0% | PASS |
| SK_ID_PREV | previous_application | 4.00% | 15% | PASS |

## Caveats
- SK_DPD_DEF ignores tolerated small debts. SK_DPD is used for behaviour signals.

## Personal data
Anonymised Kaggle competition data with numeric IDs only; no names, contact details or free text. Use is governed by the competition rules.
