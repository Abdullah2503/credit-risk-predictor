# Credit Risk Predictor

An end-to-end credit default risk service built on the **Give Me Some Credit** dataset (`150,000` rows, target `SeriousDlqin2yrs`). A lender submits an applicant's details to the FastAPI `/predict` endpoint and receives the probability of default, a cost-optimal `APPROVE`/`REJECT` decision, a risk tier, and the top SHAP reasons explaining the model's behaviour.

> **Status:** All **8 parts** are complete (EDA, Baseline, Unified Feature Pipeline, Optuna-Tuned LightGBM, Cost-Based Thresholding, SHAP Explanations, FastAPI Service, and Docker/Render Packaging).

## Folder Structure

```text
credit-risk/
├── data/                        # Raw & split CSVs (ignored by Git)
│   ├── cs-training.csv          # 150,000 rows (OpenML ID 46929, canonical Kaggle schema)
│   ├── train.csv                # 120,000 rows (80% stratified training split)
│   └── test.csv                 #  30,000 rows (20% held-out test split)
├── notebooks/
│   └── 01_eda.ipynb             # Interactive EDA mirroring src/eda.py (train only)
├── src/
│   ├── config.py                # Paths, schema constants, seeds
│   ├── data.py                  # OpenML loader, schema normalization, stratified split
│   ├── eda.py                   # Part 1: Train-only EDA report & charts
│   ├── baseline.py              # Part 2: 5-fold Stratified CV Logistic Regression baseline
│   ├── features.py              # Part 3: Leak-free CreditRiskFeatureEngineer & unified pipelines
│   ├── train.py                 # Part 4: Stratified CV comparison & Optuna-tuned LightGBM
│   ├── threshold.py             # Part 5: Cost-based threshold optimization & sensitivity analysis
│   └── explain.py               # Part 6: SHAP TreeExplainer wrapper & global summary
├── api/
│   ├── __init__.py
│   ├── schemas.py               # Part 7: Pydantic v2 request/response models (snake_case + Kaggle aliases)
│   └── main.py                  # Part 7: FastAPI app (/health, /predict)
├── tests/
│   ├── test_data_and_baseline.py
│   ├── test_features_and_train.py
│   ├── test_api_validation.py
│   └── test_threshold_explain_api.py
├── artifacts/                   # Generated plots, metrics, and models (Git keeps only the two files the API serves from)
│   ├── eda/
│   ├── explain/
│   ├── metrics/
│   └── models/
├── Dockerfile                   # Part 8: Slim Python 3.13 container (non-root uid 1000, port 7860)
├── .dockerignore
├── render.yaml                  # Part 8: Render Docker Blueprint
├── .gitignore
├── requirements.txt
└── README.md
```

## Quick Start

```powershell
# 1. Download dataset (if not present) and create stratified 80/20 split
.\.venv\Scripts\python.exe -m src.data

# 2. Part 1: EDA strictly on data/train.csv
.\.venv\Scripts\python.exe -m src.eda

# 3. Part 2: Logistic Regression baseline
.\.venv\Scripts\python.exe -m src.baseline

# 4. Parts 3 & 4: Feature pipeline comparison & Optuna-tuned LightGBM
.\.venv\Scripts\python.exe -m src.train --n-trials 30

# 5. Part 5: Cost-based threshold optimization (default FN=10, FP=1)
.\.venv\Scripts\python.exe -m src.threshold --cost-fn 10 --cost-fp 1

# 6. Part 6: Global SHAP summary & example explanations
.\.venv\Scripts\python.exe -m src.explain

# 7. Run all unit & integration tests (24 tests)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 8. Part 7: Serve API locally
.\.venv\Scripts\uvicorn.exe api.main:app --reload --port 8000
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

## Part 1 — EDA Findings (`data/train.csv`, 120,000 rows)

All statistics and plots are computed **exclusively on `data/train.csv`** (`data/test.csv`, 30,000 rows, remains untouched until evaluation):

- **Class imbalance:** `8,021` defaults (**6.68%**) vs `111,979` non-defaults (**13.96 : 1** imbalance).
- **Duplicates in train:** `412` duplicate rows.
- **Missing values:** `MonthlyIncome` (`23,832` / `19.86%`; default rate `5.53%` missing vs `6.97%` present) and `NumberOfDependents` (`3,183` / `2.65%`; default rate `4.46%` missing vs `6.74%` present).
- **Key anomalies & sentinels:**
  - `age`: `1` row with `age == 0`, `9` rows with `age > 100`.
  - Past-due codes `96` (`4` rows) and `98` (`220` rows) appear in all three delinquency columns (`224` rows total) with a **53.12% default rate** (vs **6.60%** otherwise).
  - `RevolvingUtilizationOfUnsecuredLines`: `2,642` rows `> 1.0`, `190` rows `> 10.0`, max `29,110.00`.
  - `DebtRatio`: median is **1,171.00** when `MonthlyIncome` is missing vs **0.30** when present (indicating dollar amounts rather than ratios on missing-income rows), max `326,442.00`.

## Part 3 — Unified Feature Engineering Pipeline (`src/features.py`)

`CreditRiskFeatureEngineer` is bundled directly inside the scikit-learn `Pipeline` so training and single-row API serving stay identical, with all medians and quantile caps learned strictly from training folds. It emits **29 clean `snake_case` features** including:
- Missingness & anomaly flags (`monthly_income_missing`, `dependents_missing`, `is_revolving_util_gt_1`, `is_revolving_util_extreme`, `has_past_due_sentinel`).
- Cleaned base values (`age_clean`, `revolving_util_clean`, `past_due_*_clean`, `estimated_monthly_debt`, rescaled `debt_ratio_clean`).
- Domain features (`total_past_due`, `weighted_delinquency_score`, `has_any_late_payment`, `severe_to_total_late_ratio`, `income_per_dependent`, `debt_to_income_per_dependent`, `log1p_*`, `real_estate_line_ratio`, `credit_lines_per_age`, `utilization_x_delinquency`).

## Parts 2 & 4 — Model Comparison (5-Fold Stratified CV & Held-Out Test)

No `scale_pos_weight` / `is_unbalance` is applied to the primary models so predicted default probabilities remain calibrated for cost-based thresholding.

| Model | CV ROC-AUC (mean ± std) | OOF ROC-AUC | Test ROC-AUC | CV PR-AUC | Test PR-AUC | Test Brier | OOF Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw `LogisticRegression` (Part 2) | `0.6991 ± 0.0066` | `0.6991` | `0.6929` | `0.2368` | `0.2302` | `0.0577` | `0.2249` |
| Engineered `LogisticRegression` (Part 3) | `0.8589 ± 0.0036` | `0.8589` | `0.8654` | `0.3810` | `0.3959` | `0.0492` | `0.1812` |
| Default `LightGBM` (Part 4) | `0.8644 ± 0.0039` | `0.8642` | `0.8712` | `0.3985` | `0.4139` | `0.0483` | `0.1780` |
| **Optuna-Tuned `LightGBM` (Part 4)** | **`0.8655 ± 0.0042`** | **`0.8653`** | **`0.8726`** | **`0.4021`** | **`0.4185`** | **`0.0481`** | **`0.1775`** |

## Part 5 — Cost-Based Decision Threshold (`src/threshold.py`)

Assuming **FN cost = 10** (approving a bad loan) and **FP cost = 1** (rejecting a good loan), the theoretical Bayes cutoff is `1 / (1 + 10) = 0.0909`. Sweeping out-of-fold validation predictions (`120,000` rows) yields **`optimal_threshold = 0.086`**, cutting held-out test cost by **41.6%** versus a naive `0.50` cutoff:

| Split | Policy | Threshold | Total Cost | Avg Cost / Applicant | Approval Rate | Default Rate (Approved) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| OOF Validation (120k) | **Cost-optimal** | **`0.086`** | **`39,875`** | **`0.3323`** | **`80.34%`** | **`2.29%`** |
| OOF Validation (120k) | Naive `0.50` | `0.500` | `66,514` | `0.5543` | `97.97%` | `5.58%` |
| OOF Validation (120k) | Approve all | `1.010` | `80,210` | `0.6684` | `100.00%` | `6.68%` |
| Held-Out Test (30k) | **Cost-optimal** | **`0.086`** | **`9,483`** | **`0.3161`** | **`80.85%`** | **`2.15%`** |
| Held-Out Test (30k) | Naive `0.50` | `0.500` | `16,252` | `0.5417` | `97.74%` | `5.45%` |
| Held-Out Test (30k) | Approve all | `1.010` | `20,050` | `0.6683` | `100.00%` | `6.68%` |

### Cost-Ratio Sensitivity (OOF Validation)

| FN : FP Ratio | Bayes Cutoff | Optimal Threshold | Avg Cost (Optimal) | Avg Cost (`0.50`) | Approval Rate | Default Rate (Approved) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `5:1` | `0.167` | `0.147` | `0.2135` | `0.2812` | `88.12%` | `3.05%` |
| `10:1` | `0.091` | `0.086` | `0.3323` | `0.5543` | `80.34%` | `2.29%` |
| `15:1` | `0.062` | `0.063` | `0.4112` | `0.8274` | `74.54%` | `1.87%` |
| `20:1` | `0.048` | `0.048` | `0.4745` | `1.1005` | `69.05%` | `1.60%` |

## Part 6 — SHAP Explanations (`src/explain.py`)

`CreditRiskExplainer` uses `shap.TreeExplainer` initialized once on the trained LightGBM model and maps each engineered feature to a lender-friendly label.

> **Important:** SHAP values explain **how the model arrived at a score** (model behaviour), **not** what causes default in the real world.

- **Global top drivers by mean `|SHAP|` (2,000-row sample, base log-odds `-3.5665`):** `utilization_x_delinquency` (`0.6157`), `weighted_delinquency_score` (`0.2181`), `has_any_late_payment` (`0.2090`), `age_clean` (`0.1628`), `credit_lines_per_age` (`0.1326`), `revolving_util_clean` (`0.1306`), `debt_ratio_clean` (`0.0968`), `total_past_due` (`0.0712`).
- **Additivity check:** `base_value + sum(shap) == logit(p_default)` with `0.00e+00` error on example low-risk (`p=0.0025`, `APPROVE`) and high-risk (`p=0.8192`, `REJECT`) applicants.
- Artifacts: `artifacts/explain/shap_summary.png`, `artifacts/explain/sample_explanations.json`.

## Part 7 — FastAPI Service (`api/main.py`, `api/schemas.py`)

Accepts either clean `snake_case` JSON keys or original Kaggle column aliases (`MonthlyIncome` and `NumberOfDependents` are optional).

Input rules (anything else returns `422`):
- Send exactly one of `debt_ratio` (monthly debt ÷ monthly income) or `monthly_debt` (dollars). Without a positive `monthly_income` a ratio is undefined, so `monthly_debt` is required. Raw Kaggle rows with no income already hold dollars in `DebtRatio`; send that value as `monthly_debt`.
- Late-payment counts must be `0`–`95`. `96` and `98` are special codes in the training data, not counts.
- Unknown or misspelled fields, `NaN`, and `Infinity` are rejected.

### Sample Request (`POST /predict`)
```json
{
  "revolving_utilization": 0.85,
  "age": 34,
  "past_due_30_59_days": 2,
  "debt_ratio": 0.58,
  "monthly_income": 4200.0,
  "open_credit_lines": 7,
  "past_due_90_plus_days": 1,
  "real_estate_loans": 0,
  "past_due_60_89_days": 0,
  "num_dependents": 2
}
```

### Actual Response (`200 OK`)
```json
{
  "probability_of_default": 0.472366,
  "decision": "REJECT",
  "risk_tier": "HIGH",
  "threshold_used": 0.086,
  "top_reasons": [
    {
      "feature": "weighted_delinquency_score",
      "label": "Severity-weighted past late payments",
      "value": 5.0,
      "shap_value": 1.1887,
      "direction": "increases_risk"
    },
    {
      "feature": "utilization_x_delinquency",
      "label": "Credit utilization combined with past delinquencies",
      "value": 3.4,
      "shap_value": 1.0208,
      "direction": "increases_risk"
    },
    {
      "feature": "has_any_late_payment",
      "label": "History of at least one late payment",
      "value": 1.0,
      "shap_value": 0.4688,
      "direction": "increases_risk"
    },
    {
      "feature": "total_past_due",
      "label": "Total past late payments (all tiers)",
      "value": 3.0,
      "shap_value": 0.186,
      "direction": "increases_risk"
    },
    {
      "feature": "age_clean",
      "label": "Applicant age (years)",
      "value": 34.0,
      "shap_value": 0.1658,
      "direction": "increases_risk"
    }
  ],
  "explanation_note": "SHAP values explain how the model arrived at this score; they describe model behaviour, not what causes default."
}
```

## Part 8 — Docker & Deployment

`Dockerfile` packages only the serving code (`src/`, `api/`) and required artifacts (`artifacts/models/lgbm_pipeline.joblib`, `artifacts/metrics/threshold_config.json`) on `python:3.13-slim` with `libgomp1`, running as non-root `uid=1000` on `${PORT:-7860}`:

```powershell
# Build & run locally (requires Docker Desktop)
docker build -t credit-risk-predictor .
docker run --rm -p 7860:7860 credit-risk-predictor
```

- **Hugging Face Spaces (recommended free tier — 16 GB RAM):** Create a Space with **Docker** SDK and push the repo. Listens on port `7860` by default.
- **Model files:** `artifacts/models/lgbm_pipeline.joblib` and `artifacts/metrics/threshold_config.json` are committed so the image builds from a fresh clone. After retraining, commit both together, and keep the pinned versions in `requirements.txt` equal to the ones used for training.
- **Render:** Use the included [`render.yaml`](render.yaml) Docker Blueprint (`PORT=10000`, `healthCheckPath: /health`).

## Roadmap

- [x] **Part 1:** Project setup, OpenML acquisition, stratified 80/20 split, train-only EDA
- [x] **Part 2:** Logistic Regression baseline (5-fold Stratified CV + single test benchmark)
- [x] **Part 3:** Feature engineering & unified sklearn preprocessing pipeline (`src/features.py`)
- [x] **Part 4:** LightGBM + Stratified CV + Optuna tuning (`src/train.py`)
- [x] **Part 5:** Cost-based decision threshold optimization on OOF predictions (`src/threshold.py`)
- [x] **Part 6:** Per-applicant & global SHAP `TreeExplainer` reason codes (`src/explain.py`)
- [x] **Part 7:** FastAPI `/predict` endpoint with Pydantic validation & API tests (`api/main.py`)
- [x] **Part 8:** Dockerfile, `.dockerignore`, and Render Blueprint (`render.yaml`)
