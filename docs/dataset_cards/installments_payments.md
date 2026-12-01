# Dataset card: `installments_payments`

*Generated 2026-12-01 from `reports/validation/` by `crp.validation.cards`.*

## Description
Repayment history for previous Home Credit loans: one row per payment made (or missed) against an instalment.

## Facts
| | |
|---|---|
| Source file | `installments_payments.csv` (Kaggle: Home Credit Default Risk) |
| Rows | 13,605,401 |
| Columns | 8 |
| Grain | 1 row per payment event. NOT unique on (SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER): 653,483 extra rows are partial payments of the same instalment. |
| Keys | FK SK_ID_CURR -> application, FK SK_ID_PREV -> previous_application (3.9% orphan) |
| Full-row duplicates | 0 |
| Columns > 50% null | 0 |
| Schema contract (pandera) | PASS |

## Time semantics
DAYS_INSTALMENT = due date, DAYS_ENTRY_PAYMENT = actual payment date, both <= -1 (before application).

## Most-missing columns
| Column | Null % |
|---|---|
| DAYS_ENTRY_PAYMENT | 0.02 |
| AMT_PAYMENT | 0.02 |
| SK_ID_PREV | 0.00 |
| SK_ID_CURR | 0.00 |
| NUM_INSTALMENT_VERSION | 0.00 |
| NUM_INSTALMENT_NUMBER | 0.00 |
| DAYS_INSTALMENT | 0.00 |
| AMT_INSTALMENT | 0.00 |

## Key integrity
| Key | Parent | Orphan rate | Limit | Status |
|---|---|---|---|---|
| SK_ID_CURR | application_train + application_test | 0.00% | 0% | PASS |
| SK_ID_PREV | previous_application | 3.89% | 15% | PASS |

## Caveats
- Payments are summed per instalment *before* computing lateness or underpayment, otherwise partial payments count as several late events.
- DAYS_ENTRY_PAYMENT / AMT_PAYMENT are null when no payment was recorded.

## Personal data
Anonymised Kaggle competition data with numeric IDs only; no names, contact details or free text. Use is governed by the competition rules.
