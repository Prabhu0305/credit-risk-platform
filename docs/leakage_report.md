# Leakage & split discipline: what was checked and what was caught

*Feature set v1.0.0 · data hash `8c8445f1578e` · produced by `python -m crp.pipeline leakage`
(machine-readable: `reports/leakage/leakage_report.json`, `single_feature_strength.csv`).*

## 1. Split design

| | Train | Validation | Test |
|---|---|---|---|
| Applicants | 214,919 | 46,502 | 46,090 |
| Default rate | 8.05% | 8.12% | 8.13% |
| Shared applicant IDs | 0 | 0 | 0 |

- **Why not a time-based split?** Home Credit has no absolute dates. Every `DAYS_*` /
  `MONTHS_BALANCE` value is relative to *that applicant's own* application date, so applicants
  cannot be put in calendar order. An out-of-time split would be invented, so I don't pretend
  to have one.
- **What is used instead:** a group-aware split decided by a salted SHA-256 hash of `SK_ID_CURR`
  (70/15/15). Every history row of an applicant (bureau, previous loans, instalments) ends up in
  the same split as the applicant, because features are aggregated per applicant *before* the
  split. The assignment uses no random state, gives the same result on every machine, and never
  moves existing applicants when new ones arrive.
- **Kaggle's `application_test`** (48,744 applicants, no labels) never enters training or
  evaluation. It is used only as the unlabelled "later batch" for drift monitoring.
- Validation is used for early stopping and model selection. Test is touched once, for the final report.

## 2. Automated checks (fail the pipeline)

| Check | Rule | Result |
|---|---|---|
| Target proxy | single-feature AUC > 0.70 or \|Spearman\| > 0.30 (train split only), unless reviewed | 1 flagged, reviewed, kept |
| Point-in-time | saved features must equal a fresh rebuild with the cutoff | 0 violations across 74 features |
| Split hygiene | no applicant in more than one split | 0 overlaps |

The point-in-time rule: history events must be dated **before** the application day (`day < 0`)
and before the application month (`MONTHS_BALANCE < 0`). Bureau credits whose record was
refreshed after the application are dropped. Every SQL block takes the cutoff as a parameter, so
the check rebuilds the features both **with** and **without** it.

## 3. What was caught

1. **Application-month bureau statuses (real exposure, blocked).** 610,965 `bureau_balance` rows
   have `MONTHS_BALANCE = 0`. The application month includes days *after* the application. With
   no cutoff, `bureau_bb_dpd_rate` would change for **47,833** applicants,
   `bureau_bb_dpd_rate_12m` for 24,219 and `bureau_bb_worst_status` for 1,015. These rows are excluded.
2. **Bureau records refreshed after the application (blocked).** 17 bureau credits have
   `DAYS_CREDIT_UPDATE > 0`, so their balance and status snapshot postdates the decision. Including
   them would change the debt, count and utilisation features for 17 applicants. They are excluded.
3. **`ext_source_mean` flagged as a possible target proxy (reviewed, false positive).** Single-feature
   AUC 0.717 is above the 0.70 limit. The `EXT_SOURCE_*` scores are external credit scores
   supplied *with* the application. The individual scores reach AUC 0.66-0.68 and \|Spearman\| is
   0.20 (under the 0.30 limit), so the mean is strong but not leaked. Kept, with the reasoning
   recorded in `configs/config.yaml -> leakage.reviewed_allowlist`. Any new feature crossing the
   limit still blocks the pipeline until reviewed.
4. **Grain trap in `installments_payments` (would have corrupted a feature).** The raw table has
   one row per *payment*, not per instalment: 653,483 rows are partial payments. Counted per row,
   **9.52%** of instalments look underpaid. After summing the payments per instalment, the real
   rate is **0.045%**, about 213 times lower. All instalment features collapse payments first.
5. **Sentinel dates.** `DAYS_EMPLOYED = 365243` (55,374 applicants) and `DAYS_FIRST_DUE = 365243`
   (40,645 previous applications) read as "+1,000 years". Used naively they look like future
   dates and act as a disguised "is pensioner" flag. They are mapped to NULL plus an explicit flag.
6. **A bug in the checker itself.** The first run reported `occupation_type` as a point-in-time
   violation affecting 111,996 rows. The cause was NaN != NaN when comparing categoricals under
   pandas 3, not leakage. The comparison now treats missing values explicitly. This was a
   reminder to sanity-check the checker.

## 4. Things deliberately *not* used

- `CODE_GENDER`, `NAME_FAMILY_STATUS`: protected or sensitive attributes (see model card).
- `DAYS_CREDIT_ENDDATE` (planned end date, can be positive): known at application time but
  noisy. Not needed.
- Kaggle's `application_test` labels do not exist, and no test-set statistics feed any
  feature or scaler.

## 5. How the checks are tested

`tests/test_leakage.py` adds a canary feature built from the target and asserts it is flagged.
It corrupts a saved feature column and asserts the point-in-time check fails. It also checks
that the hash split is deterministic, disjoint and stable when new applicants are added.
