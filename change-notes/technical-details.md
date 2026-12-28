# Technical change notes: API validation and deployment fixes

Branch: `fix/api-validation-and-deploy` (based on `e0f2dac`)

For the same changes in everyday language, see [simple-explanation.md](simple-explanation.md).

## Summary

| # | Defect | Fix | Main files |
| --- | --- | --- | --- |
| 1 | Docker/Render builds fail from a fresh clone because the model files are gitignored | Commit the two serving files, remove local paths from them, pin the training library versions | `.gitignore`, `requirements.txt`, `src/threshold.py`, `artifacts/` |
| 2 | `debt_ratio` is read as dollars when income is missing | Add `monthly_debt`; reject a ratio that has no income behind it | `api/schemas.py` |
| 3 | 96 or more late payments lowers the risk score | Limit late-payment counts to 0–95 | `api/schemas.py` |
| 4 | Applicants with no late payments are given a "past delinquencies" reason | Choose that label per applicant | `src/explain.py` |
| 5 | Misspelled fields and `Infinity` are scored; `NaN` causes HTTP 500 | Strict schema and a safe 422 handler | `api/schemas.py`, `api/main.py` |

**The model was not retrained.** The feature code, model, decision threshold (`0.086`) and all README metrics are unchanged. The README sample request still returns `0.472366` / `REJECT`.

## 1. Docker and Render builds

**Cause.** `Dockerfile` copies `artifacts/models/lgbm_pipeline.joblib` and `artifacts/metrics/threshold_config.json`, but `.gitignore` excluded all of `artifacts/`. A build from GitHub had nothing to copy.

**Changes**

- `.gitignore`: everything under `artifacts/` stays ignored except those two files. Git cannot re-include a file whose parent folder is ignored, so the single `artifacts/` rule became a chain of `artifacts/*`, `!artifacts/models/`, `artifacts/models/*`, and so on.
- `artifacts/models/lgbm_pipeline.joblib` (about 1.9 MB) and `artifacts/metrics/threshold_config.json` are now committed. The model is the original trained one.
- `src/threshold.py`: new helper `_portable_path()` writes `model_path` and `cost_curve_path` relative to the project. They used to be absolute, which would have published local folder names. The config was regenerated, and those two values are the only difference.
- `requirements.txt`: exact pins for the libraries the saved model depends on: `numpy==2.2.4`, `pandas==2.2.3`, `scikit-learn==1.6.1`, `joblib==1.4.2`, `lightgbm==4.7.0`. A `joblib` file is a pickle, and scikit-learn does not support loading one under a different version.

`Dockerfile` and `render.yaml` needed no edits.

## 2. Debt ratio without income

**Cause.** In the Kaggle data, `DebtRatio` holds a dollar amount when `MonthlyIncome` is missing. `CreditRiskFeatureEngineer` handles that correctly for training data. The API, however, documented `debt_ratio` as a ratio and `monthly_income` as optional, so a ratio such as `0.5` sent without income was read as 50 cents of debt.

**Changes in `ApplicantRequest`**

- `debt_ratio` is now optional.
- New optional field `monthly_debt`: monthly debt payments in dollars.
- New model validator `_check_debt_input()`:
  - exactly one of `debt_ratio` and `monthly_debt` must be sent;
  - without a positive `monthly_income`, it must be `monthly_debt`.
- New method `_raw_debt_ratio()` converts the input to the form the model was trained on:

| Input | `DebtRatio` passed to the model |
| --- | --- |
| `debt_ratio` with income | `debt_ratio` |
| `monthly_debt` with income | `monthly_debt / monthly_income` |
| `monthly_debt`, income missing or 0 | `monthly_debt` (dollars) |

A clear error was chosen over filling in a typical income, because a guessed income would silently affect a lending decision.

## 3. Late-payment limit

**Cause.** Values of 96 and above are treated as special codes (`SENTINEL_THRESHOLD = 96`), and the counts are reset to 0. The API accepted any number, so a count of 96 scored far lower than 95.

**Change.** All three late-payment fields now have `le=MAX_PAST_DUE_COUNT` (95), derived from `SENTINEL_THRESHOLD` so the two cannot drift apart. The highest genuine count in the 150,000-row dataset is 17.

## 4. Reason labels

**Cause.** `utilization_x_delinquency = revolving_util_clean * (total_past_due + 1)`. With no late payments this equals plain utilization, but the label always mentioned past delinquencies.

**Change.** New function `reason_label(feature, engineered_row)` in `src/explain.py`. When `total_past_due` is 0, this feature is labelled "Overall revolving credit utilization". Otherwise the original label is used. Scores, SHAP values and the `feature` key in the response are unchanged.

## 5. Input validation and errors

- `extra="forbid"`: unknown or misspelled fields return 422.
- `allow_inf_nan=False`: `NaN` and `Infinity` return 422.
- New `validation_error_handler` in `api/main.py`. FastAPI's default 422 body repeats the rejected input, and `NaN` cannot be written as JSON, which caused the HTTP 500. The handler returns only `type`, `loc` and `msg`, so applicant data is no longer echoed either.

## Before and after

Measured through `/predict` with the same base applicant (utilization 0.5, age 40, income 4,000, debt ratio 0.4, no late payments) unless noted.

| Request | Before | After |
| --- | --- | --- |
| README sample | `0.472366` REJECT | `0.472366` REJECT |
| Base applicant | `0.038069` APPROVE | `0.038069` APPROVE |
| 95 late payments of 90+ days | `0.646635` REJECT | `0.646635` REJECT |
| 96 late payments of 90+ days | `0.079322` APPROVE | 422 |
| No income, `debt_ratio` 0.1 | `0.043084` APPROVE | 422, asks for `monthly_debt` |
| No income, `debt_ratio` 1.0 | `0.043084` APPROVE (same score) | 422, asks for `monthly_debt` |
| No income, `monthly_debt` 400 | not supported | `0.035849` APPROVE |
| No income, `monthly_debt` 4,000 | not supported | `0.040474` APPROVE |
| Income 4,000, `monthly_debt` 1,600 | not supported | `0.038069`, same as ratio 0.4 |
| `monthlyIncome` (misspelled) | `0.043084` APPROVE | 422, names the field |
| Utilization `Infinity` | `0.094412` REJECT | 422 |
| Income `NaN` | 500 | 422 |

## Breaking changes for API clients

1. `debt_ratio` without a positive income is rejected. Send `monthly_debt`.
2. Extra fields are rejected instead of ignored.
3. Late-payment counts above 95 are rejected, including raw Kaggle rows that contain 96 or 98.
4. 422 error entries no longer include `input` or `ctx`.

## Tests

`tests/test_api_validation.py` adds 11 tests, bringing the total from 13 to 24:

- **Schema (6):** misspelled fields, the 95/96 boundary on all three late-payment fields, non-finite numbers, ratio without income, exactly one debt field, and dollar conversion.
- **Error response (1):** bad input returns 422 with only `type`, `loc` and `msg`.
- **Reason labels (2):** the label function, and a real `/predict` response.
- **Deployment (2):** every file the `Dockerfile` copies exists and is tracked by Git, and the threshold config has no absolute paths.

One existing API test sent `DebtRatio: 2400.0` with no income. It now sends `monthly_debt: 2400.0`, which has the same meaning.

The Docker image itself was not built, because Docker was not available on the machine used for this work.

## README

Updated the input rules, test count, folder notes and deployment section. The deployment section now says to commit the model and threshold config together after retraining.

## Not changed

These smaller findings from the review are still open:

- No CI, and three tests still skip on a fresh clone because they need the dataset or training reports.
- Rows with an income of 0 still have their dollar debt treated as a ratio in `debt_ratio_clean`. Fixing this needs a retrain.
- `severe_to_total_late_ratio` divides by `total + 1`, so it understates the share.
- Several of the top five reasons can describe the same late payments.
- Age is used as a model input and can appear as a reason. Check the lending rules that apply before any real use.
- 188 test rows also appear in the training data.
- Feature engineering adds little to LightGBM (cross-validated ROC-AUC 0.8641 raw, 0.8644 engineered).
- The README Quick Start does not cover creating `.venv` or installing requirements.
- `src/eda.py` crashes if `data/test.csv` is missing.
