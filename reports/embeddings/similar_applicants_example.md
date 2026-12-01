# Similar applicants: worked example

Query: test applicant `100096` (defaulted). Top-5 nearest training applicants by cosine similarity of 16-d autoencoder embeddings (FAISS `IndexFlatIP`, 214,919 vectors).

| | similarity | age_years | amt_income_total | credit_income_ratio | ext_source_mean | inst_late_rate | bureau_active_count | contract_type | TARGET |
|---|---|---|---|---|---|---|---|---|---|
| **query** | - | 67.882 | 81,000 | 3.111 | 0.372 | nan | 0.000 | Cash loans | 1 |
| 264750 | 0.9999 | 65.632 | 49,500 | 2.873 | 0.643 | nan | 0.000 | Cash loans | 0 |
| 366418 | 0.9998 | 60.613 | 90,000 | 3.250 | 0.502 | nan | 0.000 | Cash loans | 0 |
| 158845 | 0.9998 | 67.869 | 58,500 | 2.351 | 0.648 | nan | 0.000 | Cash loans | 0 |
| 281151 | 0.9998 | 62.256 | 93,600 | 2.562 | 0.644 | nan | 0.000 | Cash loans | 0 |
| 414294 | 0.9997 | 66.672 | 67,500 | 4.865 | 0.517 | nan | 0.000 | Cash loans | 0 |

kNN default-rate ROC-AUC on the test split (k=10): autoencoder **0.6120** vs PCA-16 baseline 0.5975; at k=50: 0.6696 vs 0.6412. The embedding never saw the label, so this measures how much risk structure it captures on its own. Embed + search latency: 0.148 ms per applicant.
