# Release checklist: promoting a model to production

Copy into the release ticket and tick every box. Any unchecked box blocks the release.
Release: `credit-risk-default` v____ · feature set v____ · git sha ______ · date ______

## A. Data and features
- [ ] `reports/validation/validation_report.json` → `passed: true` for the training snapshot
- [ ] Orphan rates within the limits in `configs/config.yaml`. Any new limit change has an owner sign-off
- [ ] Feature set version bumped if the SQL, registry or source data changed (manifest hashes differ)
- [ ] Every feature in the registry has a definition, source tables, owner and version
- [ ] PySpark/DuckDB parity report passed if the Spark engine is used (`reports/features/spark_parity.json`)

## B. Leakage and evaluation discipline
- [ ] `reports/leakage/leakage_report.json` → `passed: true`; every allow-listed flag has a dated reason
- [ ] Champion selected on **validation** only; test metrics computed once, after selection
- [ ] Test ROC-AUC, KS, PR-AUC, recall at the target approval rate and ECE recorded in the ticket
- [ ] Challenger beats the current champion on validation ROC-AUC (`training_results.json → promoted: true`)
- [ ] No segment (income band, contract type, region) has AUC more than 0.05 below the overall AUC. Exceptions documented
- [ ] Calibration acceptable (ECE < 0.01) or a recalibration step was added and evaluated

## C. Explainability, fairness, documentation
- [ ] SHAP global importance reviewed; no feature dominates unexpectedly versus the previous champion
- [ ] Reason codes from `/score` reviewed for 3 sample applicants (high / borderline / low risk)
- [ ] Excluded attributes (`model.excluded_features`) confirmed absent from the model's feature list
- [ ] `docs/model_card.md` updated (version, metrics, limitations); dataset cards regenerated
- [ ] Compliance / model-risk sign-off (required for any real credit use)

## D. Engineering
- [ ] CI green on the release commit (ruff, pytest incl. Spark parity, docker build)
- [ ] MLflow run has the tags `data_hash`, `feature_version`, `registry_sha256`, `features_sha256`, `git_sha`
- [ ] Model signature and input example validate; `/score` and `/batch_score` smoke-tested against the
      staging container (`docker compose up api`, `GET /model` shows the expected version and cut-off)
- [ ] p95 `/score` latency recorded from the `X-Process-Time-ms` header under a representative load

## E. Go-live and rollback
- [ ] Monitoring reference refreshed to the new champion's test predictions (`crp.pipeline monitor`)
- [ ] Alert thresholds reviewed (`configs/config.yaml → monitoring`)
- [ ] Previous champion version noted for rollback: v____ (procedure in `docs/SOP.md` §5)
- [ ] Alias moved: `@champion → v____`; API restarted; `/health` reports the new version
- [ ] First post-release drift report scheduled and an owner assigned
