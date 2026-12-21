"""Unit and integration tests for Parts 1 (data/EDA) and 2 (baseline model)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.baseline import build_baseline_pipeline
from src.config import (
    ALL_COLUMNS,
    METRICS_DIR,
    MODELS_DIR,
    RAW_FEATURES,
    TARGET_COL,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from src.data import create_train_test_split, normalize_columns


def _make_synthetic_df(n_rows: int = 100, default_count: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    target = np.zeros(n_rows, dtype=int)
    target[:default_count] = 1
    rng.shuffle(target)
    data = {
        TARGET_COL: target,
        "RevolvingUtilizationOfUnsecuredLines": rng.uniform(0, 1.5, size=n_rows),
        "age": rng.integers(21, 80, size=n_rows),
        "NumberOfTime30-59DaysPastDueNotWorse": rng.integers(0, 4, size=n_rows),
        "DebtRatio": rng.uniform(0, 2.0, size=n_rows),
        "MonthlyIncome": rng.uniform(1500, 15000, size=n_rows),
        "NumberOfOpenCreditLinesAndLoans": rng.integers(1, 20, size=n_rows),
        "NumberOfTimes90DaysLate": rng.integers(0, 3, size=n_rows),
        "NumberRealEstateLoansOrLines": rng.integers(0, 5, size=n_rows),
        "NumberOfTime60-89DaysPastDueNotWorse": rng.integers(0, 3, size=n_rows),
        "NumberOfDependents": rng.integers(0, 5, size=n_rows).astype(float),
    }
    df = pd.DataFrame(data)
    df.loc[[0, 1, 2], "MonthlyIncome"] = np.nan
    df.loc[[3, 4], "NumberOfDependents"] = np.nan
    return df


class TestDataPipeline(unittest.TestCase):
    def test_normalize_columns_handles_kaggle_and_openml_variants(self) -> None:
        raw = _make_synthetic_df(n_rows=10, default_count=2)
        raw.insert(0, "Unnamed: 0", range(1, 11))
        raw = raw.rename(
            columns={
                "NumberOfTime30-59DaysPastDueNotWorse": "NumberOfTime30_59DaysPastDueNotWorse",
                "NumberOfTime60-89DaysPastDueNotWorse": "NumberOfTime60_89DaysPastDueNotWorse",
            }
        )
        raw[TARGET_COL] = pd.Categorical(["True" if v == 1 else "False" for v in raw[TARGET_COL]])

        normalized = normalize_columns(raw)
        self.assertEqual(list(normalized.columns), ALL_COLUMNS)
        self.assertEqual(set(normalized[TARGET_COL].unique()), {0, 1})
        self.assertEqual(int(normalized[TARGET_COL].sum()), 2)
        self.assertTrue(pd.api.types.is_integer_dtype(normalized[TARGET_COL]))

    def test_create_train_test_split_is_stratified_and_disjoint(self) -> None:
        df = _make_synthetic_df(n_rows=200, default_count=20)
        # Use unique MonthlyIncome values to detect any row overlap
        df["MonthlyIncome"] = np.arange(200, dtype=float)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_path = tmp / "raw.csv"
            train_path = tmp / "train.csv"
            test_path = tmp / "test.csv"
            df.to_csv(raw_path, index=False)

            train_df, test_df = create_train_test_split(
                raw_path=raw_path,
                train_path=train_path,
                test_path=test_path,
                test_size=0.2,
                random_state=42,
            )

            self.assertEqual(len(train_df), 160)
            self.assertEqual(len(test_df), 40)
            self.assertEqual(int(train_df[TARGET_COL].sum()), 16)
            self.assertEqual(int(test_df[TARGET_COL].sum()), 4)
            overlap = set(train_df["MonthlyIncome"]).intersection(set(test_df["MonthlyIncome"]))
            self.assertEqual(len(overlap), 0)


class TestBaselinePipeline(unittest.TestCase):
    def test_baseline_handles_missing_values_and_outputs_valid_probs(self) -> None:
        df = _make_synthetic_df(n_rows=120, default_count=15)
        X = df[RAW_FEATURES]
        y = df[TARGET_COL].to_numpy(dtype=int)

        pipe = build_baseline_pipeline()
        pipe.fit(X, y)
        probs = pipe.predict_proba(X)[:, 1]

        self.assertEqual(probs.shape, (len(df),))
        self.assertFalse(np.isnan(probs).any())
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))


class TestRealArtifactsIntegration(unittest.TestCase):
    def test_real_split_and_baseline_artifacts(self) -> None:
        if not TRAIN_DATA_PATH.exists() or not (METRICS_DIR / "baseline_metrics.json").exists():
            self.skipTest("Dataset or baseline metrics not generated yet.")

        train_df = pd.read_csv(TRAIN_DATA_PATH)
        test_df = pd.read_csv(TEST_DATA_PATH)
        self.assertEqual(len(train_df), 120_000)
        self.assertEqual(len(test_df), 30_000)
        self.assertAlmostEqual(train_df[TARGET_COL].mean(), test_df[TARGET_COL].mean(), places=3)

        metrics = json.loads((METRICS_DIR / "baseline_metrics.json").read_text(encoding="utf-8"))
        oof_auc = metrics["primary_unweighted"]["oof_metrics"]["roc_auc"]
        test_auc = metrics["primary_unweighted"]["test_metrics"]["roc_auc"]
        self.assertGreater(oof_auc, 0.65)
        self.assertGreater(test_auc, 0.65)

        model = joblib.load(MODELS_DIR / "baseline_logreg.joblib")
        sample_probs = model.predict_proba(train_df[RAW_FEATURES].iloc[:10])[:, 1]
        self.assertEqual(len(sample_probs), 10)
        self.assertTrue(np.all((sample_probs >= 0.0) & (sample_probs <= 1.0)))


if __name__ == "__main__":
    unittest.main()
