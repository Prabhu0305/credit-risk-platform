# Model card: `credit-risk-default` (LightGBM, champion v4)

| | |
|---|---|
| Registry | MLflow `models:/credit-risk-default@champion` (v4; v1-v3 identical earlier runs, v5 an identical retrain rejected by the champion/challenger gate) |
| Task | Probability that an applicant has payment difficulties (Home Credit `TARGET = 1`) |
| Type | LightGBM gradient-boosted trees (987 trees, early-stopped on validation AUC) inside a sklearn pipeline with a `CategoryAligner` |
| Inputs | 74 registry features, feature set v1.0.0 (`configs/feature_registry.yaml`) |
| Output | PD in [0, 1]; decision `decline` if PD > 0.1184 (cut-off fixed on validation for an 80% approval rate) + top-5 SHAP reason codes |
| Lineage | data hash `8c8445f1578e…`, feature-registry hash, feature-file hash and git sha are logged as tags on the MLflow run |
| Owner | credit-risk-data-team (portfolio project; not a production credit decision system) |

## Intended use
- **In scope:** ranking consumer-loan applicants by default risk, setting approve/decline cut-offs,
  explaining individual scores, and demonstrating a reproducible credit-model lifecycle.
- **Out of scope:** real lending decisions. The data is a 2018 Kaggle sample from one lender and
  market, and the model has not been through regulatory model validation, bias audit or legal review.

## Data
Kaggle Home Credit Default Risk: 307,511 labelled applicants plus 7 history tables (~58M rows).
Split by a salted hash of the applicant id into train / val / test = 214,919 / 46,502 / 46,090
(default rate 8.05% / 8.12% / 8.13%). See `docs/leakage_report.md` for why no time-based split
exists and `docs/dataset_cards/` for each table.

## Performance (test split, 46,090 applicants, base rate 8.13%)

| Model | ROC-AUC | Gini | PR-AUC | KS | Recall @ 80% approval | Bad rate in approved | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.7720 | 0.544 | 0.264 | 0.402 | 54.7% | 4.62% | 0.0672 | 0.0026 |
| **LightGBM (champion)** | **0.7899** | **0.580** | **0.286** | **0.435** | **56.7%** | **4.40%** | **0.0661** | **0.0028** |

Validation ROC-AUC (used for selection): 0.7637 vs 0.7802. Both models are well calibrated
(ECE < 0.003), so the PD can be read as a probability without recalibration.
**Business reading:** approving 80% of applicants at the fixed cut-off declines 56.7% of
eventual defaulters and leaves a 4.40% bad rate in the approved book, against 8.13% if everyone were approved.

## Segment analysis (`reports/model/segments.csv`)
- **Income band** (train quintiles): AUC 0.781-0.794 in every band. The highest-income band has
  the lowest default rate (6.6%) and the highest approval rate (84.3%).
- **Contract type:** cash loans AUC 0.790. Revolving loans AUC 0.766, and recall at the shared
  cut-off is only 35.1% because the global threshold is tuned to the cash-loan majority (90% of
  volume). A product-specific cut-off is the first thing to try.
- **Region rating 1/2/3:** AUC 0.794/0.786/0.782. Approval falls from 91.0% to 69.7% as observed
  default rates rise from 4.6% to 10.7%. Predicted PD tracks the observed rate in every region
  (4.9% / 7.8% / 10.9%).

## Explainability
Global SHAP (mean |SHAP|, log-odds): `ext_source_mean` 0.363, `annuity_credit_ratio` 0.126,
`credit_goods_ratio` 0.106, `pos_remaining_instalments` 0.106, `organization_type` 0.096,
`inst_count` 0.095, `ext_source_1` 0.086, `ext_source_2` 0.085. The `/score` endpoint returns the
top-5 per-applicant contributions as reason codes (the basis for adverse-action notices). Examples are in
`reports/model/shap_applicant_*.png`: high-risk PD 0.809, borderline 0.118 (approved just under the 0.1184 cut-off), low-risk 0.001.

## Fairness and sensitive attributes
- `CODE_GENDER` and `NAME_FAMILY_STATUS` are **excluded** from the features (`model.excluded_features`).
- **Age** (`age_years`) is used. Where age may legally enter a credit model (for example US Reg B,
  as long as it does not disadvantage older applicants), this must be confirmed by compliance before any real use.
- `organization_type`, `region_rating_client` and income can act as proxies for protected
  characteristics. Segment results are reported above, but a formal disparate-impact test needs
  protected-class labels that this project does not use.

## Known limitations and risks
1. **Strong dependence on external scores.** the five `ext_source_*` features carry 20.6% of total
   mean |SHAP| (74 features), and `ext_source_mean` alone is the top feature by a factor of ~3. An outage of that feed degrades the model. The simulated outage (25% more missing
   `ext_source_3`, together with the other injected shifts) lowered AUC to 0.776 and is caught by the missing-rate alert.
2. **Feed drift in later data.** Kaggle's later batch has bureau monthly history for 99.9% of
   credits against 35.7% in training (`docs/monitoring_report.md`). Retrain or re-validate before
   scoring a population collected differently.
3. **No out-of-time validation is possible** on this dataset (relative dates only).
4. Amounts are unconverted across currencies in `bureau`. The bureau debt contains negative values (credit balances).

## Monitoring
Feature PSI (warn 0.10 / alert 0.25), prediction PSI (alert 0.20), +10 pp missing-rate jumps,
and Evidently drift share (alert 30%). Run `python -m crp.pipeline monitor`; playbook in `docs/SOP.md`.

## Reproduce
`python -m crp.pipeline all` with seed 42 gives identical metrics. This was verified by retraining
after a pandas 3 → 2 downgrade: all 74 feature columns and all metrics matched to 4 decimals.
