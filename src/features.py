"""Part 3: Unified feature engineering and preprocessing pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE, RAW_FEATURES

ENGINEERED_FEATURE_NAMES: list[str] = [
    # Missingness flags
    "monthly_income_missing",
    "dependents_missing",
    # Cleaned base features
    "revolving_util_clean",
    "is_revolving_util_gt_1",
    "is_revolving_util_extreme",
    "age_clean",
    "has_past_due_sentinel",
    "past_due_30_59_clean",
    "past_due_60_89_clean",
    "past_due_90_plus_clean",
    "monthly_income_clean",
    "dependents_clean",
    "open_credit_lines",
    "real_estate_loans",
    "estimated_monthly_debt",
    "debt_ratio_clean",
    # Domain-engineered features
    "total_past_due",
    "weighted_delinquency_score",
    "has_any_late_payment",
    "severe_to_total_late_ratio",
    "income_per_dependent",
    "log1p_monthly_income",
    "log1p_income_per_dependent",
    "log1p_estimated_monthly_debt",
    "debt_to_income_per_dependent",
    "real_estate_line_ratio",
    "non_real_estate_credit_lines",
    "credit_lines_per_age",
    "utilization_x_delinquency",
]

SENTINEL_THRESHOLD = 96.0


def _ensure_raw_dataframe(X: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame with RAW_FEATURES, got {type(X).__name__}.")
    missing = [col for col in RAW_FEATURES if col not in X.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")
    out = X[RAW_FEATURES].copy()
    for col in RAW_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


class CreditRiskFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leak-free cleaning and domain feature engineering for Give Me Some Credit.

    Learns medians and outlier caps strictly from training data during `fit`,
    and produces identical clean snake_case features for batch training and
    single-row API inference.
    """

    def __init__(self) -> None:
        pass

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CreditRiskFeatureEngineer":
        df = _ensure_raw_dataframe(X)

        valid_ages = df["age"].dropna()
        valid_ages = valid_ages[valid_ages > 0]
        self.age_median_ = float(valid_ages.median()) if len(valid_ages) > 0 else 52.0

        valid_income = df["MonthlyIncome"].dropna()
        self.income_median_ = float(valid_income.median()) if len(valid_income) > 0 else 5400.0
        self.income_cap_ = (
            float(max(valid_income.quantile(0.995), 1.0)) if len(valid_income) > 0 else 50000.0
        )

        valid_deps = df["NumberOfDependents"].dropna()
        self.dependents_median_ = float(valid_deps.median()) if len(valid_deps) > 0 else 0.0

        inc_present = df["MonthlyIncome"].notna() & (df["MonthlyIncome"] > 0)
        debt_raw = df["DebtRatio"].fillna(0.0).clip(lower=0.0)

        present_debt_ratios = debt_raw[inc_present]
        self.debt_ratio_cap_ = (
            float(max(present_debt_ratios.quantile(0.99), 1.0))
            if len(present_debt_ratios) > 0
            else 5.0
        )

        est_debt = np.where(inc_present, debt_raw * df["MonthlyIncome"].fillna(0.0), debt_raw)
        est_debt_series = pd.Series(est_debt, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
        self.est_debt_cap_ = (
            float(max(est_debt_series.quantile(0.99), 1.0)) if len(est_debt_series) > 0 else 50000.0
        )

        est_debt_clipped = np.clip(np.nan_to_num(est_debt, nan=0.0, posinf=self.est_debt_cap_, neginf=0.0), 0.0, self.est_debt_cap_)
        income_clean = df["MonthlyIncome"].fillna(self.income_median_).clip(lower=0.0, upper=self.income_cap_)
        deps_clean = df["NumberOfDependents"].fillna(self.dependents_median_).clip(lower=0.0, upper=20.0)
        inc_per_dep = income_clean / (deps_clean + 1.0)
        debt_to_inc_dep = est_debt_clipped / (inc_per_dep + 1.0)
        debt_to_inc_dep_series = pd.Series(debt_to_inc_dep, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
        self.debt_to_inc_dep_cap_ = (
            float(max(debt_to_inc_dep_series.quantile(0.99), 1.0))
            if len(debt_to_inc_dep_series) > 0
            else 50.0
        )

        self.feature_names_out_ = list(ENGINEERED_FEATURE_NAMES)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("CreditRiskFeatureEngineer must be fitted before calling transform().")

        df = _ensure_raw_dataframe(X)
        index = X.index

        # Missingness flags
        monthly_income_missing_bool = df["MonthlyIncome"].isna()
        monthly_income_missing = monthly_income_missing_bool.astype(int)
        dependents_missing = df["NumberOfDependents"].isna().astype(int)

        # Revolving utilization
        raw_rev = df["RevolvingUtilizationOfUnsecuredLines"].fillna(0.0)
        revolving_util_clean = raw_rev.clip(lower=0.0, upper=2.0)
        is_revolving_util_gt_1 = (raw_rev > 1.0).astype(int)
        is_revolving_util_extreme = (raw_rev > 2.0).astype(int)

        # Age
        age_raw = df["age"].copy()
        age_clean = age_raw.where(age_raw > 0, self.age_median_).fillna(self.age_median_).clip(lower=18.0, upper=110.0)

        # Past-due columns & sentinel handling (96/98)
        raw_pd30 = df["NumberOfTime30-59DaysPastDueNotWorse"].fillna(0.0)
        raw_pd60 = df["NumberOfTime60-89DaysPastDueNotWorse"].fillna(0.0)
        raw_pd90 = df["NumberOfTimes90DaysLate"].fillna(0.0)

        has_past_due_sentinel = (
            (raw_pd30 >= SENTINEL_THRESHOLD)
            | (raw_pd60 >= SENTINEL_THRESHOLD)
            | (raw_pd90 >= SENTINEL_THRESHOLD)
        ).astype(int)

        past_due_30_59_clean = raw_pd30.where(raw_pd30 < SENTINEL_THRESHOLD, 0.0).clip(lower=0.0)
        past_due_60_89_clean = raw_pd60.where(raw_pd60 < SENTINEL_THRESHOLD, 0.0).clip(lower=0.0)
        past_due_90_plus_clean = raw_pd90.where(raw_pd90 < SENTINEL_THRESHOLD, 0.0).clip(lower=0.0)

        # Income, dependents, credit lines
        monthly_income_clean = df["MonthlyIncome"].fillna(self.income_median_).clip(lower=0.0, upper=self.income_cap_)
        dependents_clean = df["NumberOfDependents"].fillna(self.dependents_median_).clip(lower=0.0, upper=20.0)
        open_credit_lines = df["NumberOfOpenCreditLinesAndLoans"].fillna(0.0).clip(lower=0.0)
        real_estate_loans = df["NumberRealEstateLoansOrLines"].fillna(0.0).clip(lower=0.0)

        # DebtRatio & estimated monthly debt (EDA showed missing-income rows store dollar debt)
        inc_present_pos = df["MonthlyIncome"].notna() & (df["MonthlyIncome"] > 0)
        raw_debt = df["DebtRatio"].fillna(0.0).clip(lower=0.0)
        raw_income_for_debt = df["MonthlyIncome"].fillna(0.0).clip(lower=0.0)

        estimated_monthly_debt = pd.Series(
            np.where(inc_present_pos, raw_debt * raw_income_for_debt, raw_debt),
            index=index,
            dtype=float,
        ).clip(lower=0.0, upper=self.est_debt_cap_)

        debt_ratio_clean = pd.Series(
            np.where(
                monthly_income_missing_bool,
                estimated_monthly_debt / (self.income_median_ + 1.0),
                raw_debt,
            ),
            index=index,
            dtype=float,
        ).clip(lower=0.0, upper=self.debt_ratio_cap_)

        # Domain-engineered features
        total_past_due = past_due_30_59_clean + past_due_60_89_clean + past_due_90_plus_clean
        weighted_delinquency_score = (
            past_due_30_59_clean
            + 2.0 * past_due_60_89_clean
            + 3.0 * past_due_90_plus_clean
        )
        has_any_late_payment = ((total_past_due > 0) | (has_past_due_sentinel == 1)).astype(int)
        severe_to_total_late_ratio = past_due_90_plus_clean / (total_past_due + 1.0)

        income_per_dependent = monthly_income_clean / (dependents_clean + 1.0)
        log1p_monthly_income = np.log1p(monthly_income_clean)
        log1p_income_per_dependent = np.log1p(income_per_dependent)
        log1p_estimated_monthly_debt = np.log1p(estimated_monthly_debt)
        debt_to_income_per_dependent = (
            estimated_monthly_debt / (income_per_dependent + 1.0)
        ).clip(lower=0.0, upper=self.debt_to_inc_dep_cap_)

        real_estate_line_ratio = real_estate_loans / (open_credit_lines + 1.0)
        non_real_estate_credit_lines = (open_credit_lines - real_estate_loans).clip(lower=0.0)
        credit_lines_per_age = open_credit_lines / age_clean
        utilization_x_delinquency = revolving_util_clean * (total_past_due + 1.0)

        out = pd.DataFrame(
            {
                "monthly_income_missing": monthly_income_missing,
                "dependents_missing": dependents_missing,
                "revolving_util_clean": revolving_util_clean,
                "is_revolving_util_gt_1": is_revolving_util_gt_1,
                "is_revolving_util_extreme": is_revolving_util_extreme,
                "age_clean": age_clean,
                "has_past_due_sentinel": has_past_due_sentinel,
                "past_due_30_59_clean": past_due_30_59_clean,
                "past_due_60_89_clean": past_due_60_89_clean,
                "past_due_90_plus_clean": past_due_90_plus_clean,
                "monthly_income_clean": monthly_income_clean,
                "dependents_clean": dependents_clean,
                "open_credit_lines": open_credit_lines,
                "real_estate_loans": real_estate_loans,
                "estimated_monthly_debt": estimated_monthly_debt,
                "debt_ratio_clean": debt_ratio_clean,
                "total_past_due": total_past_due,
                "weighted_delinquency_score": weighted_delinquency_score,
                "has_any_late_payment": has_any_late_payment,
                "severe_to_total_late_ratio": severe_to_total_late_ratio,
                "income_per_dependent": income_per_dependent,
                "log1p_monthly_income": log1p_monthly_income,
                "log1p_income_per_dependent": log1p_income_per_dependent,
                "log1p_estimated_monthly_debt": log1p_estimated_monthly_debt,
                "debt_to_income_per_dependent": debt_to_income_per_dependent,
                "real_estate_line_ratio": real_estate_line_ratio,
                "non_real_estate_credit_lines": non_real_estate_credit_lines,
                "credit_lines_per_age": credit_lines_per_age,
                "utilization_x_delinquency": utilization_x_delinquency,
            },
            index=index,
        )
        out = out.replace([np.inf, -np.inf], 0.0).fillna(0.0)
        return out[self.feature_names_out_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if hasattr(self, "feature_names_out_"):
            return np.asarray(self.feature_names_out_, dtype=object)
        return np.asarray(ENGINEERED_FEATURE_NAMES, dtype=object)


def build_logreg_engineered_pipeline(class_weight: str | None = None) -> Pipeline:
    """Unified pipeline: feature engineering -> scaling -> logistic regression."""
    return Pipeline(
        [
            ("features", CreditRiskFeatureEngineer()),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                    class_weight=class_weight,
                ),
            ),
        ]
    )


def build_lgbm_pipeline(lgbm_params: dict[str, Any] | None = None) -> Pipeline:
    """Unified pipeline: feature engineering -> calibrated LightGBM classifier."""
    default_params: dict[str, Any] = {
        "objective": "binary",
        "n_estimators": 500,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "subsample_for_bin": 200_000,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }
    merged = {**default_params, **(lgbm_params or {})}
    return Pipeline(
        [
            ("features", CreditRiskFeatureEngineer()),
            ("model", LGBMClassifier(**merged)),
        ]
    )
