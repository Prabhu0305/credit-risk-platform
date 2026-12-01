# Dataset card: `bureau_balance`

*Generated 2026-12-01 from `reports/validation/` by `crp.validation.cards`.*

## Description
Monthly status history of each bureau credit.

## Facts
| | |
|---|---|
| Source file | `bureau_balance.csv` (Kaggle: Home Credit Default Risk) |
| Rows | 27,299,925 |
| Columns | 3 |
| Grain | 1 row per (SK_ID_BUREAU, MONTHS_BALANCE) |
| Keys | FK SK_ID_BUREAU -> bureau (5.3% of bureau ids have no parent) |
| Full-row duplicates | 0 |
| Columns > 50% null | 0 |
| Schema contract (pandera) | PASS |

## Time semantics
MONTHS_BALANCE relative to application month (0 = application month, -1 = previous month).

## Most-missing columns
| Column | Null % |
|---|---|
| STATUS | 0.00 |
| SK_ID_BUREAU | 0.00 |
| MONTHS_BALANCE | 0.00 |

## Key integrity
| Key | Parent | Orphan rate | Limit | Status |
|---|---|---|---|---|
| SK_ID_BUREAU | bureau | 5.27% | 10% | PASS |

## Caveats
- STATUS: 0 = no DPD, 1-5 = DPD buckets of 30 days (5 = 120+ or written off), C = closed, X = unknown.
- Largest table (27.3M rows). Aggregated to the bureau credit first, then to the applicant.

## Personal data
Anonymised Kaggle competition data with numeric IDs only; no names, contact details or free text. Use is governed by the competition rules.
