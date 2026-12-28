"""Part 6: Per-applicant and global SHAP TreeExplainer explanations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.pipeline import Pipeline

from src.config import ARTIFACTS_DIR, MODELS_DIR, RANDOM_STATE, RAW_FEATURES, TRAIN_DATA_PATH
from src.data import normalize_columns
from src.threshold import THRESHOLD_CONFIG_PATH

EXPLAIN_ARTIFACTS_DIR = ARTIFACTS_DIR / "explain"

EXPLANATION_NOTE = (
    "SHAP values explain how the model arrived at this score; "
    "they describe model behaviour, not what causes default."
)

FEATURE_LABELS: dict[str, str] = {
    "monthly_income_missing": "Monthly income was not provided",
    "dependents_missing": "Number of dependents was not provided",
    "revolving_util_clean": "Revolving credit utilization ratio",
    "is_revolving_util_gt_1": "Credit utilization exceeds 100%",
    "is_revolving_util_extreme": "Extreme credit utilization (>200%)",
    "age_clean": "Applicant age (years)",
    "has_past_due_sentinel": "Special delinquency code (96/98) on record",
    "past_due_30_59_clean": "Payments 30-59 days past due (last 2 years)",
    "past_due_60_89_clean": "Payments 60-89 days past due (last 2 years)",
    "past_due_90_plus_clean": "Payments 90+ days late (last 2 years)",
    "monthly_income_clean": "Monthly income",
    "dependents_clean": "Number of dependents",
    "open_credit_lines": "Open credit lines and loans",
    "real_estate_loans": "Real estate loans and credit lines",
    "estimated_monthly_debt": "Estimated monthly debt payments",
    "debt_ratio_clean": "Debt-to-income ratio (cleaned)",
    "total_past_due": "Total past late payments (all tiers)",
    "weighted_delinquency_score": "Severity-weighted past late payments",
    "has_any_late_payment": "History of at least one late payment",
    "severe_to_total_late_ratio": "Share of late payments that were 90+ days late",
    "income_per_dependent": "Monthly income per dependent",
    "log1p_monthly_income": "Monthly income (log scale)",
    "log1p_income_per_dependent": "Income per dependent (log scale)",
    "log1p_estimated_monthly_debt": "Estimated monthly debt (log scale)",
    "debt_to_income_per_dependent": "Monthly debt relative to income per dependent",
    "real_estate_line_ratio": "Share of credit lines tied to real estate",
    "non_real_estate_credit_lines": "Non-real-estate credit lines",
    "credit_lines_per_age": "Open credit lines relative to age",
    "utilization_x_delinquency": "Credit utilization combined with past delinquencies",
}


def reason_label(feature: str, engineered_row: pd.Series) -> str:
    """Lender-facing label for one applicant's reason, matched to what the feature means for them."""
    # utilization * (late payments + 1) is plain utilization when no late payments are counted.
    if feature == "utilization_x_delinquency" and float(engineered_row["total_past_due"]) == 0.0:
        return "Overall revolving credit utilization"
    return FEATURE_LABELS.get(feature, feature)


def _extract_positive_shap(
    shap_values: Any,
    expected_value: Any,
) -> tuple[np.ndarray, float]:
    """Normalize TreeExplainer output across SHAP/LightGBM versions to positive-class log-odds."""
    if isinstance(shap_values, list):
        pos_vals = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)
        if arr.ndim == 3:
            pos_vals = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        elif arr.ndim == 2:
            pos_vals = arr
        elif arr.ndim == 1:
            pos_vals = arr.reshape(1, -1)
        else:
            raise ValueError(f"Unexpected SHAP values shape: {arr.shape}")

    exp_arr = np.asarray(expected_value, dtype=float).ravel()
    if len(exp_arr) > 1:
        base_val = float(exp_arr[1])
    elif len(exp_arr) == 1:
        base_val = float(exp_arr[0])
    else:
        raise ValueError(f"Unexpected expected_value: {expected_value!r}")

    return pos_vals, base_val


class CreditRiskExplainer:
    """Reusable SHAP TreeExplainer wrapper aligned with the unified LightGBM pipeline."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self.feature_engineer = pipeline.named_steps["features"]
        self.model = pipeline.named_steps["model"]
        self.feature_names = [str(f) for f in self.feature_engineer.get_feature_names_out()]
        self.explainer = shap.TreeExplainer(self.model)

    def explain_dataframe(self, raw_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, float]:
        """Transform raw applicant rows and return (engineered_df, shap_matrix, base_value)."""
        eng_df = self.feature_engineer.transform(raw_df)
        raw_shap = self.explainer.shap_values(eng_df)
        shap_matrix, base_value = _extract_positive_shap(raw_shap, self.explainer.expected_value)
        return eng_df, shap_matrix, base_value

    def explain_applicant(self, raw_df: pd.DataFrame, top_k: int = 5) -> dict[str, Any]:
        """Explain a single applicant row with top_k factors ordered by |SHAP value|."""
        if len(raw_df) != 1:
            raise ValueError(f"explain_applicant expects exactly 1 row, got {len(raw_df)}.")

        eng_df, shap_matrix, base_value = self.explain_dataframe(raw_df)
        row_shap = shap_matrix[0]
        row_vals = eng_df.iloc[0]

        order = np.argsort(np.abs(row_shap))[::-1][:top_k]
        top_reasons: list[dict[str, Any]] = []
        for idx in order:
            feat = self.feature_names[int(idx)]
            s_val = float(row_shap[int(idx)])
            f_val = float(row_vals[feat])
            top_reasons.append(
                {
                    "feature": feat,
                    "label": reason_label(feat, row_vals),
                    "value": round(f_val, 4),
                    "shap_value": round(s_val, 4),
                    "direction": "increases_risk" if s_val >= 0 else "decreases_risk",
                }
            )

        return {
            "base_value_log_odds": round(base_value, 6),
            "all_shap_sum": round(float(np.sum(row_shap)), 6),
            "top_reasons": top_reasons,
            "explanation_note": EXPLANATION_NOTE,
        }


def _plot_global_summary(mean_abs_shap: pd.DataFrame, out_path: Path, top_n: int = 15) -> None:
    sns.set_theme(style="whitegrid")
    top = mean_abs_shap.head(top_n).sort_values("mean_abs_shap", ascending=True)

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    bars = ax.barh(top["label"], top["mean_abs_shap"], color="#2a6f97", alpha=0.9)
    for bar, val in zip(bars, top["mean_abs_shap"]):
        ax.text(
            bar.get_width() + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=8.5,
        )
    ax.set_title(
        f"Top {top_n} Model Drivers by Mean |SHAP Value| (Log-Odds)\n"
        "(Explains model behaviour, not causal drivers of default)",
        fontsize=11.5,
        pad=12,
    )
    ax.set_xlabel("Mean |SHAP value| (average impact on log-odds)")
    ax.set_xlim(0, float(top["mean_abs_shap"].max()) * 1.18)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_global_explain(
    sample_size: int = 2000,
    model_path: Path = MODELS_DIR / "lgbm_pipeline.joblib",
    threshold_path: Path = THRESHOLD_CONFIG_PATH,
    train_path: Path = TRAIN_DATA_PATH,
    output_dir: Path = EXPLAIN_ARTIFACTS_DIR,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = joblib.load(model_path)
    threshold_cfg = json.loads(Path(threshold_path).read_text(encoding="utf-8"))
    threshold = float(threshold_cfg["optimal_threshold"])

    train_df = normalize_columns(pd.read_csv(train_path))
    sample_df = train_df[RAW_FEATURES].sample(n=min(sample_size, len(train_df)), random_state=RANDOM_STATE)

    explainer = CreditRiskExplainer(pipe)
    _, shap_matrix, base_value = explainer.explain_dataframe(sample_df)
    probs = pipe.predict_proba(sample_df)[:, 1]

    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    global_df = pd.DataFrame(
        {
            "feature": explainer.feature_names,
            "label": [FEATURE_LABELS.get(f, f) for f in explainer.feature_names],
            "mean_abs_shap": mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False)

    summary_plot_path = output_dir / "shap_summary.png"
    _plot_global_summary(global_df, summary_plot_path)

    # Pick one concrete low-risk approved applicant and one high-risk rejected applicant
    low_pos = int(np.argmin(probs))
    high_pos = int(np.argmax(probs))
    examples: dict[str, Any] = {}
    for key, pos in [("low_risk_approved", low_pos), ("high_risk_rejected", high_pos)]:
        raw_row = sample_df.iloc[[pos]]
        prob = float(probs[pos])
        decision = "REJECT" if prob >= threshold else "APPROVE"
        exp = explainer.explain_applicant(raw_row, top_k=5)
        logit_p = math.log(min(max(prob, 1e-12), 1.0 - 1e-12) / (1.0 - min(max(prob, 1e-12), 1.0 - 1e-12)))
        reconstructed_logit = exp["base_value_log_odds"] + exp["all_shap_sum"]
        examples[key] = {
            "raw_input": {
                col: (None if pd.isna(raw_row.iloc[0][col]) else float(raw_row.iloc[0][col]))
                for col in RAW_FEATURES
            },
            "probability_of_default": round(prob, 6),
            "decision": decision,
            "threshold_used": threshold,
            "additivity_check": {
                "base_plus_shap_sum": round(reconstructed_logit, 6),
                "model_logit": round(logit_p, 6),
                "abs_error": round(abs(reconstructed_logit - logit_p), 6),
            },
            **exp,
        }

    report = {
        "sample_size": int(len(sample_df)),
        "base_value_log_odds": round(base_value, 6),
        "explanation_note": EXPLANATION_NOTE,
        "global_top_features": [
            {
                "feature": str(row["feature"]),
                "label": str(row["label"]),
                "mean_abs_shap": round(float(row["mean_abs_shap"]), 5),
            }
            for _, row in global_df.head(15).iterrows()
        ],
        "examples": examples,
        "summary_plot_path": str(summary_plot_path),
    }

    explanations_path = output_dir / "sample_explanations.json"
    explanations_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"SHAP global explanation computed on {len(sample_df):,} rows (base log-odds = {base_value:.4f}).")
    print("Top 8 features by mean |SHAP|:")
    for item in report["global_top_features"][:8]:
        print(f"  {item['feature']:30s} {item['mean_abs_shap']:.4f}  ({item['label']})")
    for key, ex in examples.items():
        err = ex["additivity_check"]["abs_error"]
        print(
            f"  Example [{key}]: p={ex['probability_of_default']:.4f}, "
            f"decision={ex['decision']}, additivity_err={err:.2e}"
        )
    print(f"Saved SHAP artifacts to {output_dir}")
    return report


def main() -> None:
    run_global_explain()


if __name__ == "__main__":
    main()
