# Dataset card: `application_test`

*Generated 2026-12-01 from `reports/validation/` by `crp.validation.cards`.*

## Description
Same schema as application_train without TARGET. Kaggle's held-out applicants. Used here only as an unlabelled 'later batch' for drift monitoring (step 6).

## Facts
| | |
|---|---|
| Source file | `application_test.csv` (Kaggle: Home Credit Default Risk) |
| Rows | 48,744 |
| Columns | 121 |
| Grain | 1 row per applicant (SK_ID_CURR) |
| Keys | PK SK_ID_CURR, no overlap with train |
| Full-row duplicates | 0 |
| Columns > 50% null | 29 |
| Schema contract (pandera) | PASS |

## Time semantics
As application_train.

## Most-missing columns
| Column | Null % |
|---|---|
| COMMONAREA_MODE | 68.72 |
| COMMONAREA_MEDI | 68.72 |
| COMMONAREA_AVG | 68.72 |
| NONLIVINGAPARTMENTS_MODE | 68.41 |
| NONLIVINGAPARTMENTS_MEDI | 68.41 |
| NONLIVINGAPARTMENTS_AVG | 68.41 |
| FONDKAPREMONT_MODE | 67.28 |
| LIVINGAPARTMENTS_MODE | 67.25 |

## Caveats
- No labels, so it is never used for training or evaluation.

## Personal data
Anonymised Kaggle competition data with numeric IDs only; no names, contact details or free text. Use is governed by the competition rules.
