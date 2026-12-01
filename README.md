# Credit Risk Feature & Evaluation Platform

End-to-end credit-default platform on the public **Kaggle Home Credit Default Risk** data (307,511
applicants, 7 history tables, ~58M rows). It covers validated ingestion, 74 documented SQL + PySpark
features, automated leakage checks, MLflow-tracked models with a registry, SHAP reason codes, applicant
embeddings with FAISS, Evidently drift monitoring, a FastAPI scoring service, and a Prefect/Airflow
pipeline, with Docker and CI.

| Test ROC-AUC | KS | Recall @ 80% approval | Bad rate approved | Tests |
|---|---|---|---|---|
| **0.790** (LightGBM) vs 0.772 (logistic) | 0.435 | 56.7% of defaulters declined | 4.40% (vs 8.13% base) | 42 pytest |

## Architecture

```mermaid
flowchart LR
  subgraph Ingest["1 · Validate"]
    RAW[(Kaggle CSVs<br/>8 tables)] --> PQ[Typed Parquet<br/>+ sha256 data hash]
    PQ --> VAL{pandera contracts<br/>key integrity<br/>duplicates}
  end
  subgraph Feat["2 · Features"]
    VAL -->|pass| SQL[DuckDB SQL<br/>window functions]
    VAL -->|pass| SPK[PySpark port<br/>parity-tested]
    REG[[feature_registry.yaml]] -.enforced.-> FS
    SQL --> FS[(features v1.0.0<br/>versioned Parquet<br/>+ manifest)]
    SPK --> FS
  end
  subgraph Gate["3 · Leakage gate"]
    FS --> LK{target proxy<br/>point-in-time diff<br/>split overlap}
  end
  subgraph ML["4 · Train & evaluate"]
    LK -->|pass| TR[LogReg + LightGBM]
    TR --> MLF[(MLflow tracking<br/>params · metrics · lineage)]
    MLF --> MR[[Model Registry<br/>@champion]]
    MR --> EV[ROC/PR/KS · calibration<br/>segments · SHAP]
  end
  subgraph Emb["5 · Embeddings"]
    FS --> AE[Autoencoder 16-d] --> FAISS[(FAISS index)]
  end
  subgraph Mon["6 · Monitor"]
    MR --> DR[Evidently + PSI<br/>alerts]
  end
  subgraph Serve["7 · Serve"]
    MR --> API[FastAPI<br/>/score · /batch_score]
  end
  ORCH[Prefect flow / Airflow DAG] -.orchestrates.-> Ingest & Feat & Gate & ML & Emb & Mon
```

## Results

### Models (held-out test split, 46,090 applicants, base default rate 8.13%)

| Model | ROC-AUC | Gini | PR-AUC | KS | Recall @ 80% approval | Bad rate in approved | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.7720 | 0.544 | 0.264 | 0.402 | 54.7% | 4.62% | 0.0672 | 0.0026 |
| **LightGBM (champion)** | **0.7899** | **0.580** | **0.286** | **0.435** | **56.7%** | **4.40%** | **0.0661** | **0.0028** |

Selected on validation ROC-AUC (0.7802 vs 0.7637). The approval cut-off (PD 0.1184) is fixed on
validation and then applied to test.

![ROC, PR and calibration](reports/model/roc_pr_calibration.png)
![Segment error analysis](reports/model/segments.png)

<p float="left">
  <img src="reports/model/shap_global.png" width="44%"/>
  <img src="reports/model/shap_applicant_borderline.png" width="54%"/>
</p>

### What the platform caught (details: [leakage report](docs/leakage_report.md), [monitoring report](docs/monitoring_report.md))
- **Partial-payment grain trap:** counted per payment row, 9.52% of instalments look underpaid;
  per instalment the real rate is 0.045% (213× inflation avoided).
- **Point-in-time exposure:** 610,965 application-month `bureau_balance` rows would have changed
  `bureau_bb_dpd_rate` for 47,833 applicants. 17 bureau records refreshed after the application are excluded.
- **Validation gate fired** on credit-card loans with no parent record (10.9% vs a flat 10% limit).
  The fix was per-key limits: applicant links must have 0% orphans.
- **Feed drift in the later batch:** bureau monthly-history coverage of 35.7% in training vs 99.9% in
  Kaggle's test applicants (PSI 1.58), plus a new pricing grid (`annuity_credit_ratio` PSI 1.00).

### Drift monitoring

![PSI overview](reports/monitoring/psi_overview.png)

| Batch | Status | Alerts / warnings | Evidently drift share | Prediction PSI |
|---|---|---|---|---|
| Control (validation split) | OK | 0 / 0 | 0% | 0.001 |
| Kaggle `application_test` (later batch) | ALERT | 4 / 3 | 20% | 0.006 |
| Simulated shift (income +25%, `ext_source_3` outage, product mix) | ALERT | 2 / 5 | 8% | 0.002 |

<img src="reports/monitoring/kaggle_application_test/evidently_drift.png" width="60%"/>

### Embeddings
16-d autoencoder over 68 numeric features + missing indicators. FAISS `IndexFlatIP` over 214,919
training applicants, 0.15 ms per query. The embedding is label-free, yet the default rate of an applicant's 50 nearest
neighbours reaches test ROC-AUC **0.670** (PCA-16 baseline 0.641).
[Worked example](reports/embeddings/similar_applicants_example.md).

### Engineering
- Spark/DuckDB parity: 11 instalment features identical for 339,587 applicants (max diff 2.8e-14).
- Champion/challenger gate: every candidate is registered, and `@champion` moves only on a validation improvement.
- Reproducibility: seed 42 and a hash split. A pandas 3→2 downgrade reproduced all 74 feature columns and every metric.

## Repository layout

```
configs/            config.yaml (paths, seeds, thresholds) · feature_registry.yaml (74 features)
src/crp/
  data/             download · ingest (CSV→Parquet + hash) · synthetic (schema-faithful test data)
  validation/       pandera schemas · profiling + key integrity · dataset-card generator
  features/sql/     application · bureau · previous_application · installments · pos_cash · credit_card
  features/         build (versioned Parquet) · registry · spark_features · parity
  split.py          deterministic group-aware hash split
  leakage.py        target-proxy, point-in-time and split checks
  models/           train (MLflow + registry) · evaluate (segments, SHAP) · metrics · transformers
  embeddings/       autoencoder · similar (FAISS)
  monitoring/       drift (Evidently + PSI alerts)
  serving/app.py    FastAPI
  pipeline.py       CLI: python -m crp.pipeline <stage>|all
orchestration/      prefect_flow.py · airflow/dags/credit_risk_dag.py
docker/ · docker-compose.yml · .github/workflows/ci.yml
docs/               dataset_cards/ · leakage_report · monitoring_report · model_card · SOP · release_checklist
reports/            committed outputs (validation, features, leakage, model, embeddings, monitoring)
tests/              42 tests, synthetic data only (no Kaggle download needed in CI)
```

## Setup

**Requirements:** Python 3.11. Java 17 only for the optional PySpark engine. About 4 GB disk for data.

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
pip install --no-deps -e .
pytest                                                   # 42 tests on synthetic data, ~2 min
```

**Get the data:** accept the rules at kaggle.com/competitions/home-credit-default-risk, then either put
your API token in `kaggle.json` (git-ignored) / `KAGGLE_API_TOKEN` and run `python -m crp.data.download`, or
unzip the competition files into `data/raw/`.

**Run the pipeline:**

```bash
python orchestration/prefect_flow.py          # or: python -m crp.pipeline all   (~6 min end to end)
python -m crp.pipeline leakage                # any single stage
mlflow ui --backend-store-uri sqlite:///mlflow.db     # runs, metrics, registry at http://localhost:5000
uvicorn crp.serving.app:app --port 8000               # API docs at http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" \
  -d '{"applicant_id": 1, "features": {"ext_source_mean": 0.31, "annuity_credit_ratio": 0.05,
       "contract_type": "Cash loans", "inst_late_rate": 0.2}}'
curl -X POST "localhost:8000/batch_score?format=json" -F "file=@applicants.csv"
```

**Docker:**

```bash
docker compose up -d mlflow
docker compose --profile pipeline run --rm pipeline     # trains and registers against the MLflow server
docker compose up -d api
docker compose --profile airflow up -d airflow          # optional Airflow UI on :8080
```

## Notes and honest limitations
- The Docker image and compose stack are built by CI (`docker` job). They were not run on the
  development machine (no Docker installed there). The Airflow DAG is syntax-checked but was
  only executed through the equivalent Prefect flow.
- Feast was optional and is not included: Feast 0.68 forces pandas < 3 and other downgrades. The
  versioned Parquet plus the registry play the offline feature-store role.
- Home Credit has only relative dates, so there is no true out-of-time validation (see the leakage report).
- Data: anonymised Kaggle competition data with numeric IDs, no real personal data. Raw files are
  not redistributed.
