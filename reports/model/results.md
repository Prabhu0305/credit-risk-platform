## Test-set results (46,090 applicants, base rate 8.13%)

| Model | ROC-AUC | Gini | PR-AUC | KS | Recall @ 80% approval | Bad rate approved | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| logreg | 0.7720 | 0.5439 | 0.2642 | 0.4020 | 54.7% | 4.62% | 0.0672 | 0.0026 |
| lightgbm (champion) | 0.7899 | 0.5799 | 0.2862 | 0.4353 | 56.7% | 4.40% | 0.0661 | 0.0028 |

## Segments (champion, cut-off fixed on validation)

| Segment | Level | n | Default rate | Mean PD | ROC-AUC | Approval rate | Recall @ cut-off |
|---|---|---|---|---|---|---|---|
| income_band | Q1 low | 9,082 | 7.93% | 8.32% | 0.785 | 79.1% | 56.8% |
| income_band | Q2 | 8,040 | 9.30% | 8.52% | 0.792 | 78.4% | 59.5% |
| income_band | Q3 | 10,304 | 8.75% | 8.44% | 0.781 | 78.2% | 57.0% |
| income_band | Q4 | 8,364 | 8.31% | 8.09% | 0.794 | 79.6% | 58.9% |
| income_band | Q5 high | 10,300 | 6.61% | 6.67% | 0.792 | 84.3% | 50.9% |
| contract_type | Cash loans | 41,637 | 8.44% | 8.22% | 0.790 | 79.1% | 58.1% |
| contract_type | Revolving loans | 4,453 | 5.19% | 5.58% | 0.766 | 88.5% | 35.1% |
| region_rating_client | 1 | 4,848 | 4.56% | 4.91% | 0.794 | 91.0% | 38.0% |
| region_rating_client | 2 | 33,994 | 8.09% | 7.78% | 0.786 | 80.7% | 55.1% |
| region_rating_client | 3 | 7,248 | 10.69% | 10.90% | 0.782 | 69.7% | 67.7% |
