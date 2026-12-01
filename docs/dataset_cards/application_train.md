# Dataset card: `application_train`

*Generated 2026-12-01 from `reports/validation/` by `crp.validation.cards`.*

## Description
One row per loan application with the label. Static applicant information captured at application time (income, credit amount, family, housing, employment, external bureau scores) plus normalised building statistics.

## Facts
| | |
|---|---|
| Source file | `application_train.csv` (Kaggle: Home Credit Default Risk) |
| Rows | 307,511 |
| Columns | 122 |
| Grain | 1 row per applicant (SK_ID_CURR) |
| Keys | PK SK_ID_CURR |
| Full-row duplicates | 0 |
| Columns > 50% null | 41 |
| Schema contract (pandera) | PASS |

## Time semantics
Day 0 is the application date. DAYS_* are negative offsets before application.

## Most-missing columns
| Column | Null % |
|---|---|
| COMMONAREA_MODE | 69.87 |
| COMMONAREA_MEDI | 69.87 |
| COMMONAREA_AVG | 69.87 |
| NONLIVINGAPARTMENTS_MODE | 69.43 |
| NONLIVINGAPARTMENTS_MEDI | 69.43 |
| NONLIVINGAPARTMENTS_AVG | 69.43 |
| FONDKAPREMONT_MODE | 68.39 |
| LIVINGAPARTMENTS_MODE | 68.35 |

## Caveats
- TARGET=1: client had payment difficulties (late >X days on at least one of the first Y instalments); positive rate ~8.1%, so the data is imbalanced.
- DAYS_EMPLOYED uses the sentinel 365243 (~1,000 years) for 55,374 rows (18.0%), almost all pensioners/unemployed. It is replaced with NULL plus an anomaly flag in features.
- 41 columns are >50% null, almost all normalised housing statistics (*_AVG/_MODE/_MEDI). They are not used as features.
- CODE_GENDER and NAME_FAMILY_STATUS are present but excluded from the model (fair-lending policy, see model card).

## Personal data
Anonymised Kaggle competition data with numeric IDs only; no names, contact details or free text. Use is governed by the competition rules.
