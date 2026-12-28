"""Tests for API input checks, applicant-specific reason labels, and deployable artifacts."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest

import pandas as pd
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.main import app
from api.schemas import MAX_PAST_DUE_COUNT, ApplicantRequest
from src.config import MODELS_DIR, PROJECT_ROOT
from src.explain import FEATURE_LABELS, reason_label
from src.threshold import THRESHOLD_CONFIG_PATH

VALID = {
    "revolving_utilization": 0.5,
    "age": 40,
    "past_due_30_59_days": 0,
    "debt_ratio": 0.4,
    "monthly_income": 4000.0,
    "open_credit_lines": 6,
    "past_due_90_plus_days": 0,
    "real_estate_loans": 1,
    "past_due_60_89_days": 0,
    "num_dependents": 1,
}
PAST_DUE_FIELDS = ("past_due_30_59_days", "past_due_60_89_days", "past_due_90_plus_days")


def _payload(drop: tuple[str, ...] = (), **changes: object) -> dict[str, object]:
    return {**{k: v for k, v in VALID.items() if k not in drop}, **changes}


class TestApplicantRequestValidation(unittest.TestCase):
    def test_misspelled_field_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "monthlyIncome"):
            ApplicantRequest(**_payload(monthlyIncome=4000.0))

    def test_special_code_range_is_not_accepted_as_a_late_payment_count(self) -> None:
        self.assertEqual(MAX_PAST_DUE_COUNT, 95)
        for field in PAST_DUE_FIELDS:
            with self.subTest(field=field):
                ApplicantRequest(**_payload(**{field: 95}))
                for count in (96, 98, 500):
                    with self.assertRaises(ValidationError):
                        ApplicantRequest(**_payload(**{field: count}))

    def test_non_finite_numbers_are_rejected(self) -> None:
        for field in ("revolving_utilization", "debt_ratio", "monthly_income"):
            for value in (float("inf"), float("nan")):
                with self.subTest(field=field, value=value), self.assertRaises(ValidationError):
                    ApplicantRequest(**_payload(**{field: value}))

    def test_debt_ratio_without_income_is_rejected(self) -> None:
        for changes in ({"monthly_income": None}, {"monthly_income": 0.0}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValidationError, "monthly_debt"):
                ApplicantRequest(**_payload(**changes))
        with self.assertRaisesRegex(ValidationError, "monthly_debt"):
            ApplicantRequest(**_payload(drop=("monthly_income",)))

    def test_exactly_one_debt_field_is_required(self) -> None:
        with self.assertRaisesRegex(ValidationError, "exactly one"):
            ApplicantRequest(**_payload(monthly_debt=1600.0))
        with self.assertRaisesRegex(ValidationError, "exactly one"):
            ApplicantRequest(**_payload(drop=("debt_ratio",)))

    def test_monthly_debt_is_converted_to_the_training_convention(self) -> None:
        def debt_ratio(**changes: object) -> float:
            request = ApplicantRequest(**_payload(drop=("debt_ratio",), monthly_debt=1600.0, **changes))
            return float(request.to_raw_dataframe().loc[0, "DebtRatio"])

        self.assertAlmostEqual(debt_ratio(), 0.4)
        self.assertEqual(debt_ratio(monthly_income=None), 1600.0)
        self.assertEqual(debt_ratio(monthly_income=0.0), 1600.0)


class TestValidationErrorResponse(unittest.TestCase):
    def test_bad_input_returns_422_without_echoing_applicant_data(self) -> None:
        # No lifespan here: validation runs before the model is needed.
        client = TestClient(app, raise_server_exceptions=False)
        cases = {
            "nan": _payload(monthly_income=float("nan")),
            "infinity": _payload(revolving_utilization=float("inf")),
            "misspelled": _payload(monthlyIncome=98765.0),
            "no income": _payload(monthly_income=None),
        }
        for name, payload in cases.items():
            with self.subTest(case=name):
                resp = client.post(
                    "/predict", content=json.dumps(payload), headers={"content-type": "application/json"}
                )
                self.assertEqual(resp.status_code, 422)
                for error in resp.json()["detail"]:
                    self.assertEqual(set(error), {"type", "loc", "msg"})


class TestReasonLabels(unittest.TestCase):
    def test_utilization_label_mentions_delinquency_only_when_present(self) -> None:
        feature = "utilization_x_delinquency"
        clean = reason_label(feature, pd.Series({"total_past_due": 0.0}))
        late = reason_label(feature, pd.Series({"total_past_due": 2.0}))
        self.assertNotIn("delinquenc", clean.lower())
        self.assertEqual(late, FEATURE_LABELS[feature])

    def test_served_reasons_for_applicant_without_late_payments(self) -> None:
        if not (MODELS_DIR / "lgbm_pipeline.joblib").exists() or not THRESHOLD_CONFIG_PATH.exists():
            self.skipTest("Serving artifacts not available.")
        with TestClient(app) as client:
            resp = client.post("/predict", params={"top_k": 10}, json=_payload(revolving_utilization=1.5))
        self.assertEqual(resp.status_code, 200)
        reasons = {r["feature"]: r for r in resp.json()["top_reasons"]}
        self.assertIn("utilization_x_delinquency", reasons)
        self.assertNotIn("delinquenc", reasons["utilization_x_delinquency"]["label"].lower())


class TestDeployableArtifacts(unittest.TestCase):
    def test_dockerfile_copies_only_files_that_git_ships(self) -> None:
        dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
        sources = re.findall(r"^COPY\s+(?:--\S+\s+)*(\S+)\s+\S+\s*$", dockerfile, flags=re.MULTILINE)
        self.assertIn("artifacts/models/lgbm_pipeline.joblib", sources)
        for source in sources:
            with self.subTest(source=source):
                self.assertTrue((PROJECT_ROOT / source).exists())
                if shutil.which("git") and (PROJECT_ROOT / ".git").exists():
                    tracked = subprocess.run(
                        ["git", "ls-files", "--error-unmatch", source], cwd=PROJECT_ROOT, capture_output=True
                    )
                    self.assertEqual(tracked.returncode, 0, f"{source} is not tracked by Git")

    def test_threshold_config_has_no_machine_specific_paths(self) -> None:
        config = json.loads(THRESHOLD_CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(config["model_path"], "artifacts/models/lgbm_pipeline.joblib")
        self.assertEqual(config["cost_curve_path"], "artifacts/metrics/threshold_cost_curve.png")


if __name__ == "__main__":
    unittest.main()
