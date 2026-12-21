"""Unit and integration tests for Parts 3 (features) and 4 (LightGBM training)."""

from __future__ import annotations

import json
import unittest

import joblib
import numpy as np
import pandas as pd

from src.config import METRICS_DIR, MODELS_DIR, RAW_FEATURES, TARGET_COL, TRAIN_DATA_PATH
from src.features import (
    ENGINEERED_FEATURE_NAMES,
    CreditRiskFeatureEngineer,
    build_lgbm_pipeline,
)


def _make_sample_df(n_rows: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    target = np.zeros(n_rows, dtype=int)
    target[: max(10, n_rows // 6)] = 1
    rng.shuffle(target)

    df = pd.DataFrame(
        {
            TARGET_COL: target,
            "RevolvingUtilizationOfUnsecuredLines": rng.uniform(0.0, 1.5, size=n_rows),
            "age": rng.integers(20, 80, size=n_rows).astype(float),
            "NumberOfTime30-59DaysPastDueNotWorse": rng.integers(0, 3, size=n_rows).astype(float),
            "DebtRatio": rng.uniform(0.0, 1.2, size=n_rows),
            "MonthlyIncome": rng.uniform(2000.0, 15000.0, size=n_rows),
            "NumberOfOpenCreditLinesAndLoans": rng.integers(1, 18, size=n_rows).astype(float),
            "NumberOfTimes90DaysLate": rng.integers(0, 2, size=n_rows).astype(float),
            "NumberRealEstateLoansOrLines": rng.integers(0, 4, size=n_rows).astype(float),
            "NumberOfTime60-89DaysPastDueNotWorse": rng.integers(0, 2, size=n_rows).astype(float),
            "NumberOfDependents": rng.integers(0, 4, size=n_rows).astype(float),
        }
    )
    # Inject real-world quirks seen in EDA
    df.loc[0, "age"] = 0.0
    df.loc[1, "NumberOfTime30-59DaysPastDueNotWorse"] = 98.0
    df.loc[1, "NumberOfTime60-89DaysPastDueNotWorse"] = 98.0
    df.loc[1, "NumberOfTimes90DaysLate"] = 98.0
    df.loc[2, "RevolvingUtilizationOfUnsecuredLines"] = 5000.0
    df.loc[3, "MonthlyIncome"] = np.nan
    df.loc[3, "DebtRatio"] = 1200.0
    df.loc[4, "NumberOfDependents"] = np.nan
    return df


class TestFeatureEngineer(unittest.TestCase):
    def test_feature_engineer_cleaning_and_domain_features(self) -> None:
        df = _make_sample_df(80)
        fe = CreditRiskFeatureEngineer()
        out = fe.fit_transform(df[RAW_FEATURES])

        self.assertEqual(list(out.columns), list(fe.get_feature_names_out()))
        self.assertEqual(list(out.columns), ENGINEERED_FEATURE_NAMES)
        self.assertFalse(out.isna().any().any())
        self.assertTrue(np.isfinite(out.to_numpy(dtype=float)).all())

        # Row 0: age==0 replaced by positive median
        self.assertGreaterEqual(float(out.loc[0, "age_clean"]), 18.0)
        # Row 1: sentinel 98 flagged & cleaned to 0
        self.assertEqual(int(out.loc[1, "has_past_due_sentinel"]), 1)
        self.assertEqual(float(out.loc[1, "past_due_30_59_clean"]), 0.0)
        self.assertEqual(float(out.loc[1, "past_due_60_89_clean"]), 0.0)
        self.assertEqual(float(out.loc[1, "past_due_90_plus_clean"]), 0.0)
        self.assertEqual(int(out.loc[1, "has_any_late_payment"]), 1)
        # Row 2: extreme revolving utilization clipped & flagged
        self.assertEqual(float(out.loc[2, "revolving_util_clean"]), 2.0)
        self.assertEqual(int(out.loc[2, "is_revolving_util_gt_1"]), 1)
        self.assertEqual(int(out.loc[2, "is_revolving_util_extreme"]), 1)
        # Row 3: missing income flagged & DebtRatio rescaled by income_median_
        self.assertEqual(int(out.loc[3, "monthly_income_missing"]), 1)
        expected_ratio = min(1200.0 / (fe.income_median_ + 1.0), fe.debt_ratio_cap_)
        self.assertAlmostEqual(float(out.loc[3, "debt_ratio_clean"]), expected_ratio, places=5)
        # Row 4: missing dependents flagged
        self.assertEqual(int(out.loc[4, "dependents_missing"]), 1)
        # Domain features check
        self.assertAlmostEqual(
            float(out.loc[5, "total_past_due"]),
            float(
                out.loc[5, "past_due_30_59_clean"]
                + out.loc[5, "past_due_60_89_clean"]
                + out.loc[5, "past_due_90_plus_clean"]
            ),
            places=6,
        )
        self.assertAlmostEqual(
            float(out.loc[5, "income_per_dependent"]),
            float(out.loc[5, "monthly_income_clean"] / (out.loc[5, "dependents_clean"] + 1.0)),
            places=6,
        )

    def test_feature_engineer_single_row_serving_consistency(self) -> None:
        df = _make_sample_df(60)
        fe = CreditRiskFeatureEngineer().fit(df[RAW_FEATURES])
        batch_out = fe.transform(df[RAW_FEATURES])

        for row_idx in [0, 1, 2, 3, 4, 10]:
            single_out = fe.transform(df[RAW_FEATURES].iloc[[row_idx]])
            pd.testing.assert_frame_equal(
                single_out.reset_index(drop=True),
                batch_out.iloc[[row_idx]].reset_index(drop=True),
            )

    def test_feature_engineer_no_test_leakage(self) -> None:
        train_df = _make_sample_df(60)
        fe = CreditRiskFeatureEngineer().fit(train_df[RAW_FEATURES])

        unseen_df = _make_sample_df(5, seed=99)
        unseen_df["MonthlyIncome"] = np.nan
        unseen_df["age"] = 0.0
        unseen_df["DebtRatio"] = 1e9
        unseen_out = fe.transform(unseen_df[RAW_FEATURES])

        self.assertTrue((unseen_out["monthly_income_clean"] == fe.income_median_).all())
        self.assertTrue((unseen_out["age_clean"] == fe.age_median_).all())
        self.assertTrue((unseen_out["estimated_monthly_debt"] <= fe.est_debt_cap_).all())


class TestLGBMPipeline(unittest.TestCase):
    def test_lgbm_pipeline_fit_predict_synthetic(self) -> None:
        df = _make_sample_df(160)
        X = df[RAW_FEATURES]
        y = df[TARGET_COL].to_numpy(dtype=int)

        pipe = build_lgbm_pipeline({"n_estimators": 20, "num_leaves": 7})
        pipe.fit(X, y)
        probs = pipe.predict_proba(X)[:, 1]

        self.assertEqual(probs.shape, (len(df),))
        self.assertFalse(np.isnan(probs).any())
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))


class TestRealTrainedArtifacts(unittest.TestCase):
    def test_real_trained_pipeline_and_improvement(self) -> None:
        pipeline_path = MODELS_DIR / "lgbm_pipeline.joblib"
        comparison_path = METRICS_DIR / "model_comparison.json"
        if not pipeline_path.exists() or not comparison_path.exists() or not TRAIN_DATA_PATH.exists():
            self.skipTest("Trained LightGBM artifacts not generated yet.")

        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        raw_oof = comparison["models"]["logreg_raw_baseline"]["oof_metrics"]
        tuned_oof = comparison["models"]["lgbm_optuna_tuned"]["oof_metrics"]

        self.assertGreater(tuned_oof["roc_auc"], 0.84)
        self.assertGreater(tuned_oof["roc_auc"], raw_oof["roc_auc"])
        self.assertGreater(tuned_oof["pr_auc"], raw_oof["pr_auc"])

        pipe = joblib.load(pipeline_path)
        sample_raw = pd.read_csv(TRAIN_DATA_PATH, nrows=10)[RAW_FEATURES]
        batch_probs = pipe.predict_proba(sample_raw)[:, 1]
        single_prob = pipe.predict_proba(sample_raw.iloc[[0]])[:, 1]

        self.assertEqual(len(batch_probs), 10)
        self.assertTrue(np.all((batch_probs >= 0.0) & (batch_probs <= 1.0)))
        self.assertAlmostEqual(float(single_prob[0]), float(batch_probs[0]), places=6)


if __name__ == "__main__":
    unittest.main()
