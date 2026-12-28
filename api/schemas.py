"""Pydantic v2 request and response schemas for the Credit Risk API."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import RAW_FEATURES
from src.features import SENTINEL_THRESHOLD

# Counts from 96 up are special codes in the training data, so the model would not read them as counts.
MAX_PAST_DUE_COUNT = int(SENTINEL_THRESHOLD) - 1


class ApplicantRequest(BaseModel):
    """Input schema accepting either snake_case fields or original Kaggle column names."""

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "revolving_utilization": 0.25,
                "age": 42,
                "past_due_30_59_days": 0,
                "debt_ratio": 0.32,
                "monthly_income": 6500.0,
                "open_credit_lines": 8,
                "past_due_90_plus_days": 0,
                "real_estate_loans": 1,
                "past_due_60_89_days": 0,
                "num_dependents": 1,
            }
        },
    )

    revolving_utilization: float = Field(
        ...,
        alias="RevolvingUtilizationOfUnsecuredLines",
        ge=0.0,
        description="Total balance on unsecured credit lines divided by credit limits.",
    )
    age: int = Field(
        ...,
        alias="age",
        ge=18,
        le=120,
        description="Age of the applicant in years.",
    )
    past_due_30_59_days: int = Field(
        ...,
        alias="NumberOfTime30-59DaysPastDueNotWorse",
        ge=0,
        le=MAX_PAST_DUE_COUNT,
        description="Times 30-59 days past due in the past 2 years.",
    )
    debt_ratio: float | None = Field(
        default=None,
        alias="DebtRatio",
        ge=0.0,
        description=(
            "Monthly debt payments, alimony, and living costs divided by gross monthly income. "
            "Requires a positive monthly_income; otherwise send monthly_debt."
        ),
    )
    monthly_debt: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Monthly debt payments, alimony, and living costs in dollars. "
            "Send instead of debt_ratio; required when monthly_income is missing or 0."
        ),
    )
    monthly_income: float | None = Field(
        default=None,
        alias="MonthlyIncome",
        ge=0.0,
        description="Gross monthly income (optional; without it, send monthly_debt).",
    )
    open_credit_lines: int = Field(
        ...,
        alias="NumberOfOpenCreditLinesAndLoans",
        ge=0,
        description="Number of open loans and credit lines.",
    )
    past_due_90_plus_days: int = Field(
        ...,
        alias="NumberOfTimes90DaysLate",
        ge=0,
        le=MAX_PAST_DUE_COUNT,
        description="Times 90+ days past due in the past 2 years.",
    )
    real_estate_loans: int = Field(
        ...,
        alias="NumberRealEstateLoansOrLines",
        ge=0,
        description="Number of mortgage and real estate loans/lines.",
    )
    past_due_60_89_days: int = Field(
        ...,
        alias="NumberOfTime60-89DaysPastDueNotWorse",
        ge=0,
        le=MAX_PAST_DUE_COUNT,
        description="Times 60-89 days past due in the past 2 years.",
    )
    num_dependents: int | None = Field(
        default=None,
        alias="NumberOfDependents",
        ge=0,
        le=30,
        description="Number of dependents excluding the applicant (optional).",
    )

    @model_validator(mode="after")
    def _check_debt_input(self) -> ApplicantRequest:
        if (self.debt_ratio is None) == (self.monthly_debt is None):
            raise ValueError("Send exactly one of debt_ratio or monthly_debt.")
        if self.monthly_debt is None and not self.monthly_income:
            raise ValueError("debt_ratio needs a positive monthly_income; without one, send monthly_debt in dollars.")
        return self

    def _raw_debt_ratio(self) -> float:
        """Return DebtRatio as the training data stores it: a ratio, or dollars when income is missing or 0."""
        if self.monthly_debt is None:
            return float(self.debt_ratio)
        if self.monthly_income:
            return float(self.monthly_debt) / float(self.monthly_income)
        return float(self.monthly_debt)

    def to_raw_dataframe(self) -> pd.DataFrame:
        """Convert validated applicant input into a 1-row DataFrame matching RAW_FEATURES."""
        row = {
            "RevolvingUtilizationOfUnsecuredLines": float(self.revolving_utilization),
            "age": float(self.age),
            "NumberOfTime30-59DaysPastDueNotWorse": float(self.past_due_30_59_days),
            "DebtRatio": self._raw_debt_ratio(),
            "MonthlyIncome": (None if self.monthly_income is None else float(self.monthly_income)),
            "NumberOfOpenCreditLinesAndLoans": float(self.open_credit_lines),
            "NumberOfTimes90DaysLate": float(self.past_due_90_plus_days),
            "NumberRealEstateLoansOrLines": float(self.real_estate_loans),
            "NumberOfTime60-89DaysPastDueNotWorse": float(self.past_due_60_89_days),
            "NumberOfDependents": (None if self.num_dependents is None else float(self.num_dependents)),
        }
        return pd.DataFrame([row], columns=RAW_FEATURES)


class ReasonFactor(BaseModel):
    feature: str
    label: str
    value: float
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]


class PredictionResponse(BaseModel):
    probability_of_default: float
    decision: Literal["APPROVE", "REJECT"]
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]
    threshold_used: float
    top_reasons: list[ReasonFactor]
    explanation_note: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    threshold: float
    cost_ratio_fn_to_fp: float
