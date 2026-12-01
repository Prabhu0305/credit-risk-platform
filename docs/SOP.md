# Pipeline SOP: running, gates and incident response

**Audience:** whoever runs or is on call for the credit-risk pipeline. Every stage is idempotent and
can be rerun on its own: `python -m crp.pipeline <stage>`.

## 1. Stages, owners and gates

| # | Stage | Command | Gate (pipeline stops if...) | Typical runtime* |
|---|---|---|---|---|
| 1 | Ingest + validate | `validate` | pandera contract fails, full-row duplicates, orphan rate above the per-key limit | ~45 s |
| 2 | Features | `features` | a built column is missing from the registry, or vice versa; the version exists with a different data/registry hash | ~15 s (DuckDB), ~60 s (Spark) |
| 3 | Leakage | `leakage` | unreviewed target-proxy flag, point-in-time mismatch, or applicant id overlap between splits | ~35 s |
| 4 | Train | `train` | - (always registers; promotes only if val ROC-AUC beats the champion) | ~60 s |
| 5 | Evaluate | `evaluate` | - (writes reports, logs artefacts to the champion run) | ~25 s |
| 6 | Embed | `embed` | - | ~2 min |
| 7 | Monitor | `monitor` | - (writes alerts; see section 4) | ~2 min |

\*Full Kaggle data, 12-core laptop, 16 GB RAM. Orchestrated by `orchestration/prefect_flow.py`
(daily 06:00 UTC with `--serve`) or the equivalent Airflow DAG.

## 2. Routine run
1. Put the new raw extracts in `data/raw/` (or run `python -m crp.data.download`).
2. `python orchestration/prefect_flow.py` (or `python -m crp.pipeline all`).
3. Check `reports/validation/validation_report.json` (`passed: true`), `reports/leakage/leakage_report.json`
   (`passed: true`), `reports/model/training_results.json` (`promoted`) and
   `reports/monitoring/monitoring_summary.json` (status per batch).
4. If a new champion was promoted, follow `docs/release_checklist.md` before the API serves it in production.

## 3. When a gate fails
| Symptom | First checks | Typical resolution |
|---|---|---|
| `DataValidationError`, schema | `validation_report.json -> tables.<t>.schema.failures` (column, check, count) | Upstream fix. Change the contract only with a written reason in `schemas.py` |
| Orphan rate above limit | `foreign_keys[]`: which child/parent pair, and the baseline in `config.yaml` | Partial extract? Re-pull. A structural change needs owner sign-off to raise the limit |
| Registry mismatch | error lists undocumented / unbuilt features | Document the feature in `feature_registry.yaml` and bump `features.version` |
| `v<x> exists but registry or data changed` | intended change? | Bump `features.version`. Never overwrite a released feature version |
| `LeakageError: unreviewed` | `target_proxy.flagged` values | Investigate the feature lineage. Allow-list only with a dated reason in `config.yaml` |
| `LeakageError: pit` | `point_in_time.violations` | A SQL change removed or altered a cutoff. Fix the SQL; never allow-list |

## 4. Monitoring alerts: response playbook
| Alert | Severity | Action within | Response |
|---|---|---|---|
| Missing-rate jump >= +10 pp | ALERT | same day | Treat as a feed outage: contact the data provider and check ingestion logs. If an external score is down, consider a fallback policy (manual review band) |
| Prediction PSI >= 0.20 | ALERT | 1 business day | Approval volumes will move. Inform credit-policy owners, compare the score-band mix, decide on cut-off review or retrain |
| Feature PSI >= 0.25 | ALERT | 1 week | Root-cause it: population shift, product/pricing change, or feed change. Example found: `bureau_balance` coverage 35.7% → 99.9% |
| Drift share >= 30% | ALERT | 1 week | Broad population change: schedule retrain + revalidation |
| Feature PSI 0.10-0.25 | WARN | next review | Track the trend over 3 runs and escalate if it persists |

Retrain trigger: any ALERT that is root-caused as a genuine population change, or labelled
performance (once outcomes mature) below val ROC-AUC − 0.02. A retrained model goes through the
champion/challenger gate and the release checklist like any other.

## 5. Rollback
`MlflowClient().set_registered_model_alias("credit-risk-default", "champion", <previous_version>)`,
then restart the API (`docker compose restart api`). The API loads the alias at start-up, so no
redeploy of code is needed. Record the rollback reason as a tag on the model version.

## 6. Reproducibility rules
- Seeds fixed in `configs/config.yaml` (`seed: 42`). The split is a deterministic hash (no RNG).
- Every model run carries `data_hash`, `feature_version`, `registry_sha256`, `features_sha256`, `git_sha`.
- Feature versions are immutable. Dependencies are pinned in `requirements.txt` / `requirements-lock.txt`.
- No real personal data. Kaggle credentials stay in git-ignored `kaggle.json` / env vars.
