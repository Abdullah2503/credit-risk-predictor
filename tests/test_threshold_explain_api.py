"""Unit and integration tests for Parts 5 (threshold), 6 (SHAP), and 7 (FastAPI)."""

from __future__ import annotations

import json
import math
import unittest

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from src.config import MODELS_DIR, RAW_FEATURES, TRAIN_DATA_PATH
from src.explain import EXPLANATION_NOTE, CreditRiskExplainer
from src.threshold import THRESHOLD_CONFIG_PATH, evaluate_threshold, find_optimal_threshold


class TestThresholdOptimization(unittest.TestCase):
    def test_find_optimal_threshold_beats_naive_on_synthetic(self) -> None:
        rng = np.random.default_rng(42)
        n = 20_000
        probs = np.clip(rng.beta(1.0, 12.0, size=n), 0.001, 0.999)
        y = (rng.uniform(size=n) < probs).astype(int)

        opt_thr, sweep_df = find_optimal_threshold(y, probs, cost_fn=10.0, cost_fp=1.0)
        self.assertGreater(len(sweep_df), 100)
        # Bayes optimal cutoff for FN=10, FP=1 is 1/(1+10) = 0.0909
        self.assertAlmostEqual(opt_thr, 1.0 / 11.0, delta=0.04)

        opt_cost = evaluate_threshold(y, probs, opt_thr, 10.0, 1.0)["total_cost"]
        naive_cost = evaluate_threshold(y, probs, 0.50, 10.0, 1.0)["total_cost"]
        all_approve_cost = evaluate_threshold(y, probs, 1.01, 10.0, 1.0)["total_cost"]
        self.assertLess(opt_cost, naive_cost)
        self.assertLess(opt_cost, all_approve_cost)

    def test_real_threshold_config_beats_baselines(self) -> None:
        if not THRESHOLD_CONFIG_PATH.exists():
            self.skipTest("Threshold config not generated yet.")

        cfg = json.loads(THRESHOLD_CONFIG_PATH.read_text(encoding="utf-8"))
        thr = float(cfg["optimal_threshold"])
        self.assertGreater(thr, 0.03)
        self.assertLess(thr, 0.25)

        for split_key in ["oof_policies", "test_policies"]:
            policies = cfg[split_key]
            self.assertLess(policies["cost_optimal"]["total_cost"], policies["naive_050"]["total_cost"])
            self.assertLess(policies["cost_optimal"]["total_cost"], policies["approve_all"]["total_cost"])


class TestSHAPExplainer(unittest.TestCase):
    def test_shap_explainer_additivity_and_structure(self) -> None:
        model_path = MODELS_DIR / "lgbm_pipeline.joblib"
        if not model_path.exists() or not TRAIN_DATA_PATH.exists():
            self.skipTest("Trained model or dataset not available.")

        pipe = joblib.load(model_path)
        sample = pd.read_csv(TRAIN_DATA_PATH, nrows=5)[RAW_FEATURES]
        explainer = CreditRiskExplainer(pipe)

        for idx in range(len(sample)):
            row = sample.iloc[[idx]]
            prob = float(pipe.predict_proba(row)[0, 1])
            exp = explainer.explain_applicant(row, top_k=5)

            self.assertEqual(len(exp["top_reasons"]), 5)
            self.assertEqual(exp["explanation_note"], EXPLANATION_NOTE)
            for reason in exp["top_reasons"]:
                self.assertIn(reason["direction"], {"increases_risk", "decreases_risk"})
                self.assertTrue(reason["label"])

            p_clip = min(max(prob, 1e-12), 1.0 - 1e-12)
            logit_p = math.log(p_clip / (1.0 - p_clip))
            reconstructed = exp["base_value_log_odds"] + exp["all_shap_sum"]
            self.assertLess(abs(reconstructed - logit_p), 1e-2)


class TestFastAPIService(unittest.TestCase):
    def test_api_health_and_predict_low_and_high_risk(self) -> None:
        model_path = MODELS_DIR / "lgbm_pipeline.joblib"
        if not model_path.exists() or not THRESHOLD_CONFIG_PATH.exists():
            self.skipTest("Serving artifacts not available.")

        with TestClient(app) as client:
            health_resp = client.get("/health")
            self.assertEqual(health_resp.status_code, 200)
            health_data = health_resp.json()
            self.assertEqual(health_data["status"], "ok")
            self.assertTrue(health_data["model_loaded"])
            threshold = health_data["threshold"]

            # Low-risk applicant (snake_case fields)
            low_payload = {
                "revolving_utilization": 0.03,
                "age": 55,
                "past_due_30_59_days": 0,
                "debt_ratio": 0.18,
                "monthly_income": 12000.0,
                "open_credit_lines": 7,
                "past_due_90_plus_days": 0,
                "real_estate_loans": 1,
                "past_due_60_89_days": 0,
                "num_dependents": 0,
            }
            low_resp = client.post("/predict", json=low_payload)
            self.assertEqual(low_resp.status_code, 200)
            low_data = low_resp.json()
            self.assertEqual(low_data["decision"], "APPROVE")
            self.assertLess(low_data["probability_of_default"], threshold)
            self.assertEqual(len(low_data["top_reasons"]), 5)
            self.assertIn("not what causes default", low_data["explanation_note"])

            # High-risk applicant (original Kaggle aliases + missing MonthlyIncome, so debt is in dollars)
            high_payload = {
                "RevolvingUtilizationOfUnsecuredLines": 1.15,
                "age": 28,
                "NumberOfTime30-59DaysPastDueNotWorse": 4,
                "monthly_debt": 2400.0,
                "MonthlyIncome": None,
                "NumberOfOpenCreditLinesAndLoans": 6,
                "NumberOfTimes90DaysLate": 3,
                "NumberRealEstateLoansOrLines": 0,
                "NumberOfTime60-89DaysPastDueNotWorse": 2,
                "NumberOfDependents": 2,
            }
            high_resp = client.post("/predict", json=high_payload)
            self.assertEqual(high_resp.status_code, 200)
            high_data = high_resp.json()
            self.assertEqual(high_data["decision"], "REJECT")
            self.assertEqual(high_data["risk_tier"], "HIGH")
            self.assertGreaterEqual(high_data["probability_of_default"], threshold)
            self.assertEqual(len(high_data["top_reasons"]), 5)

            # Invalid payload -> Pydantic 422 validation error
            bad_payload = {**low_payload, "age": 10, "debt_ratio": -0.5}
            bad_resp = client.post("/predict", json=bad_payload)
            self.assertEqual(bad_resp.status_code, 422)


if __name__ == "__main__":
    unittest.main()
