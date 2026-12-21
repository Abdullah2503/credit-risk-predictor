# Credit Risk Predictor

An end-to-end credit default risk service built on the **Give Me Some Credit** dataset (`150,000` rows, target `SeriousDlqin2yrs`). A lender submits an applicant's details and receives the probability of default, an approve/reject decision based on a cost-optimal threshold, and the top model-level reasons behind the prediction.

> **Status:** Parts **1–4** are complete (EDA, Baseline, Unified Feature Engineering Pipeline, and Stratified CV + Optuna-Tuned LightGBM). Parts 5–8 are next.

## Folder Structure

```text
credit-risk/
├── data/                 # Raw & split CSVs (ignored by Git)
│   ├── cs-training.csv   # 150,000 rows (OpenML ID 46929, canonical Kaggle schema)
│   ├── train.csv         # 120,000 rows (80% stratified training split)
│   └── test.csv          #  30,000 rows (20% held-out test split)
├── notebooks/
│   └── 01_eda.ipynb      # Interactive EDA mirroring src/eda.py (train only)
├── src/
│   ├── config.py         # Paths, schema constants, seeds
│   ├── data.py           # OpenML loader, schema normalization, stratified split
│   ├── eda.py            # Train-only EDA report & charts
│   ├── baseline.py       # Part 2: 5-fold Stratified CV Logistic Regression baseline
│   ├── features.py       # Part 3: Leak-free CreditRiskFeatureEngineer & unified pipelines
│   └── train.py          # Part 4: Stratified CV comparison & Optuna-tuned LightGBM
├── api/                  # Upcoming (FastAPI + Pydantic)
├── tests/
│   ├── test_data_and_baseline.py
│   └── test_features_and_train.py
├── artifacts/            # Generated plots, metrics, and models (ignored by Git)
│   ├── eda/
│   ├── metrics/
│   └── models/
├── .gitignore
├── requirements.txt
└── README.md
```

## Quick Start

Activate or invoke the project virtual environment (Python 3.13):

```powershell
# 1. Download dataset (if not present) and create stratified 80/20 split
.\.venv\Scripts\python.exe -m src.data

# 2. Run Part 1 EDA strictly on data/train.csv
.\.venv\Scripts\python.exe -m src.eda

# 3. Run Part 2 Logistic Regression baseline (5-fold Stratified CV + single test benchmark)
.\.venv\Scripts\python.exe -m src.baseline

# 4. Run Parts 3 & 4 feature pipeline comparison & Optuna-tuned LightGBM
.\.venv\Scripts\python.exe -m src.train --n-trials 30

# 5. Run unit & integration tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Part 1 — EDA Findings (`data/train.csv`, 120,000 rows)

All statistics and plots are computed **exclusively on `data/train.csv`** (`data/test.csv`, 30,000 rows, remains untouched until final evaluation):

- **Class imbalance:** `8,021` defaults (**6.68%**) vs `111,979` non-defaults (**13.96 : 1** imbalance). Accuracy would be misleading, so we track **ROC-AUC** and **PR-AUC** (plus **Brier Score** and **Log Loss** for probability calibration).
- **Duplicates in train:** `412` duplicate rows.
- **Missing values:**
  - `MonthlyIncome`: **23,832** missing (**19.86%**) — default rate `5.53%` when missing vs `6.97%` when present.
  - `NumberOfDependents`: **3,183** missing (**2.65%**) — default rate `4.46%` when missing vs `6.74%` when present.
- **Key anomalies & sentinel values:**
  - `age`: `1` row with `age == 0`, `9` rows with `age > 100`.
  - Past-due sentinel codes `96` (`4` rows) and `98` (`220` rows) appear in all three delinquency columns (`224` rows total) with a **53.12% default rate** (vs **6.60%** otherwise).
  - `RevolvingUtilizationOfUnsecuredLines`: `2,642` rows `> 1.0`, `190` rows `> 10.0`, max `29,110.00`.
  - `DebtRatio`: median is **1,171.00** when `MonthlyIncome` is missing vs **0.30** when present (indicating dollar amounts rather than ratios on missing-income rows), max `326,442.00`.
- **Top Spearman correlations with default:** `NumberOfTimes90DaysLate` (`+0.3408`), `NumberOfTime60-89DaysPastDueNotWorse` (`+0.2723`), `NumberOfTime30-59DaysPastDueNotWorse` (`+0.2551`), `RevolvingUtilizationOfUnsecuredLines` (`+0.2394`), `age` (`-0.1178`).

## Part 3 — Unified Feature Engineering Pipeline (`src/features.py`)

`CreditRiskFeatureEngineer` is a scikit-learn `BaseEstimator`/`TransformerMixin` bundled directly inside the model `Pipeline` so training and single-row API serving cannot drift, with all medians and quantile caps learned strictly from training folds:

- **Missingness & anomaly flags:** `monthly_income_missing`, `dependents_missing`, `is_revolving_util_gt_1`, `is_revolving_util_extreme`, `has_past_due_sentinel`.
- **Cleaning:** replaces `age <= 0` with training median; converts `96`/`98` past-due sentinels to `0` after flagging; clips `RevolvingUtilizationOfUnsecuredLines` to `[0, 2]`; reconstructs `estimated_monthly_debt` and rescales `DebtRatio` on missing-income rows where EDA revealed raw dollar amounts were stored.
- **29 clean `snake_case` features total** (ready for LightGBM & SHAP), including domain features such as:
  - `total_past_due`, `weighted_delinquency_score`, `has_any_late_payment`, `severe_to_total_late_ratio`
  - `income_per_dependent`, `debt_to_income_per_dependent`, `log1p_*` transforms
  - `real_estate_line_ratio`, `non_real_estate_credit_lines`, `credit_lines_per_age`, `utilization_x_delinquency`

## Parts 2 & 4 — Model Comparison (5-Fold Stratified CV & Held-Out Test)

No `scale_pos_weight` / `is_unbalance` is applied to the primary models so predicted default probabilities remain well-calibrated for Part 5 cost-based threshold optimization.

| Model | CV ROC-AUC (mean ± std) | OOF ROC-AUC | Test ROC-AUC | CV PR-AUC | Test PR-AUC | Test Brier | OOF Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw `LogisticRegression` (Part 2) | `0.6991 ± 0.0066` | `0.6991` | `0.6929` | `0.2368` | `0.2302` | `0.0577` | `0.2249` |
| Engineered `LogisticRegression` (Part 3) | `0.8589 ± 0.0036` | `0.8589` | `0.8654` | `0.3810` | `0.3959` | `0.0492` | `0.1812` |
| Default `LightGBM` (Part 4) | `0.8644 ± 0.0039` | `0.8642` | `0.8712` | `0.3985` | `0.4139` | `0.0483` | `0.1780` |
| **Optuna-Tuned `LightGBM` (Part 4)** | **`0.8655 ± 0.0042`** | **`0.8653`** | **`0.8726`** | **`0.4021`** | **`0.4185`** | **`0.0481`** | **`0.1775`** |

*(Part 2 also recorded a comparison `LogisticRegression(class_weight="balanced")` at CV ROC-AUC `0.7845 ± 0.0039` / PR-AUC `0.2992`, with degraded Brier `0.1834`.)*

### Best Optuna Configuration (Trial #21 of 30; 25 completed, 5 pruned)
- `learning_rate`: `0.01204`, `n_estimators`: `732` (1.1× mean early-stopping iteration `665.4`)
- `num_leaves`: `23`, `max_depth`: `5`, `min_child_samples`: `49`
- `subsample`: `0.6001` (`subsample_freq`: `1`), `colsample_bytree`: `0.9196`
- `reg_alpha`: `0.01247`, `reg_lambda`: `8.3971`, `min_split_gain`: `0.02748`

### Top 8 Features by Gain (Tuned LightGBM)
1. `utilization_x_delinquency` — **33.92%**
2. `weighted_delinquency_score` — **29.32%**
3. `has_any_late_payment` — **10.84%**
4. `revolving_util_clean` — **4.17%**
5. `age_clean` — **2.80%**
6. `credit_lines_per_age` — **2.74%**
7. `debt_ratio_clean` — **2.30%**
8. `estimated_monthly_debt` — **2.05%**

## Roadmap

- [x] **Part 1:** Project setup, OpenML acquisition, stratified 80/20 split, train-only EDA
- [x] **Part 2:** Logistic Regression baseline (5-fold Stratified CV + single test benchmark)
- [x] **Part 3:** Feature engineering & unified sklearn preprocessing pipeline (`src/features.py`)
- [x] **Part 4:** LightGBM + Stratified CV + Optuna tuning (`src/train.py`)
- [ ] **Part 5:** Cost-based decision threshold optimization on OOF predictions
- [ ] **Part 6:** Per-applicant SHAP `TreeExplainer` reason codes
- [ ] **Part 7:** FastAPI `/predict` endpoint with Pydantic validation & API tests
- [ ] **Part 8:** Dockerfile & deployment (Hugging Face Spaces / Render)
