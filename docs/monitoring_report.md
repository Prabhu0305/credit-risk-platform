# Monitoring: drift report and alert thresholds

*Produced by `python -m crp.pipeline monitor`. Machine-readable: `reports/monitoring/monitoring_summary.json`
and `reports/monitoring/<batch>/summary.json`. Interactive Evidently reports:
`reports/monitoring/<batch>/drift_report.html` and `data_quality_report.html`.*

**Reference:** the held-out test split (46,090 applicants) scored by the champion, `credit-risk-default@champion`.

## Alert thresholds (`configs/config.yaml -> monitoring`)

| Check | WARN | ALERT | Why this level |
|---|---|---|---|
| Feature PSI (per feature) | >= 0.10 | >= 0.25 | Industry convention for scorecards: < 0.10 stable, 0.10-0.25 investigate, > 0.25 significant shift |
| Prediction PSI (score distribution) | >= 0.10 | >= 0.20 | The score drives approvals, so the tolerance is tighter than for features |
| Missing-rate increase (per feature) | - | >= +10 pp | Usually a broken upstream feed, not real population change |
| Evidently share of drifted features | - | >= 30% | Wasserstein (numeric) / Jensen-Shannon (categorical), Evidently's large-sample defaults |

PSI treats missing values as their own bin, so a feed outage appears as drift even when the
non-missing values look normal.

## Results

| Batch | Rows | Status | Alerts / warnings | Drift share | Prediction PSI | Mean PD (ref -> batch) | AUC on batch |
|---|---|---|---|---|---|---|---|
| `control_val`: same population (validation split) | 46,502 | **OK** | 0 / 0 | 0% | 0.001 | 7.97% -> 7.97% | - |
| `kaggle_application_test`: real later batch, unlabelled | 48,744 | **ALERT** | 4 / 3 | 20% | 0.006 | 7.97% -> 7.29% | n/a (no labels) |
| `simulated_shift`: injected drift | 46,502 | **ALERT** | 2 / 5 | 8% | 0.002 | 7.97% -> 7.60% | 0.776 |

![PSI overview](../reports/monitoring/psi_overview.png)

### Control: no false alarms
The validation split comes from the same population as the reference. No feature reaches PSI
0.10 and nothing alerts, which shows the thresholds are not so tight that they fire on sampling noise.

### Kaggle `application_test`: two real upstream changes
1. **Bureau monthly-history coverage changed (PSI ~1.58 on `bureau_bb_dpd_rate`, `_12m` and
   `bureau_bb_worst_status`).** Only 35.7% of training applicants' bureau credits have any
   `bureau_balance` history, against **99.9%** for the later batch. Those features are therefore
   missing for 70.1% of training applicants but only 13.3% of the new batch. This is a change in
   the data feed, not in the applicants. The model learned what a *missing* history means in the
   old feed, so its scores for these applicants are less trustworthy than the low prediction PSI suggests.
2. **New pricing grid (PSI 1.00 on `annuity_credit_ratio`).** The batch's most common
   payment-to-credit ratios (0.0513, 0.0511, 0.0790) never occur in training, and training's most
   common values (0.0500, 0.0294) never occur in the batch. That looks like a new rate card.
   Contract mix also moved (PSI 0.22: almost no revolving loans in the batch).

Prediction PSI stayed at 0.006, so the score distribution is stable, but there are no labels to
confirm performance. **Action (per `docs/SOP.md`):** open a data-feed ticket for the
`bureau_balance` coverage change. Consider retraining once labelled outcomes for the new feed
arrive, or temporarily dropping `bureau_bb_*` and comparing validation AUC.

### Simulated shift: alerts fire where the drift was injected
Injected: +25% nominal income, `ext_source_3` missing for 25% more applicants, 20% of cash loans
switched to revolving, +2 bureau enquiries for 30%. Every derived ratio was recomputed so the batch
stays internally consistent. Detected: `amt_income_total` PSI 0.28 (ALERT), `ext_source_3`
missing rate +19.5 pp (ALERT), and WARNs on `contract_type`, `annuity_income_ratio`,
`income_per_family_member` and `credit_income_ratio`. ROC-AUC on the shifted batch is 0.776 (vs
0.790 on clean test), and the score barely moved (prediction PSI 0.002), because the model leans on
ratios and external scores that the shift affects only mildly.

## Screenshots
Headless Edge renders of the Evidently reports:
`reports/monitoring/kaggle_application_test/evidently_drift.png`,
`reports/monitoring/simulated_shift/evidently_drift.png`, `reports/monitoring/control_val/evidently_drift.png`.
