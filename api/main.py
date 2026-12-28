"""Part 7: FastAPI /predict service with LightGBM inference and SHAP explanations."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import ApplicantRequest, HealthResponse, PredictionResponse, ReasonFactor
from src.config import MODELS_DIR
from src.explain import CreditRiskExplainer
from src.threshold import THRESHOLD_CONFIG_PATH

DEFAULT_MODEL_PATH = MODELS_DIR / "lgbm_pipeline.joblib"


def _compute_risk_tier(prob: float, threshold: float) -> str:
    if prob < threshold * 0.5:
        return "LOW"
    if prob < threshold:
        return "MEDIUM"
    return "HIGH"


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    threshold_path = Path(os.getenv("THRESHOLD_CONFIG_PATH", str(THRESHOLD_CONFIG_PATH)))

    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found at {model_path}")
    if not threshold_path.exists():
        raise FileNotFoundError(f"Threshold config not found at {threshold_path}")

    pipeline = joblib.load(model_path)
    threshold_cfg = json.loads(threshold_path.read_text(encoding="utf-8"))
    explainer = CreditRiskExplainer(pipeline)

    app.state.pipeline = pipeline
    app.state.explainer = explainer
    app.state.threshold = float(threshold_cfg["optimal_threshold"])
    app.state.cost_ratio = float(threshold_cfg["cost_ratio_fn_to_fp"])
    app.state.model_loaded = True
    yield


app = FastAPI(
    title="Credit Risk Predictor API",
    description=(
        "Predicts 2-year serious delinquency probability using a unified "
        "scikit-learn + Optuna-tuned LightGBM pipeline, applies a cost-optimal "
        "decision threshold, and returns top SHAP reason factors."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return 422 without echoing the input: it is applicant data, and NaN/Infinity cannot be sent as JSON."""
    errors = [{"type": err["type"], "loc": list(err["loc"]), "msg": err["msg"]} for err in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "Credit Risk Predictor API",
        "version": app.version,
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs",
        },
    }


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    if not getattr(request.app.state, "model_loaded", False):
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")
    return HealthResponse(
        status="ok",
        model_loaded=True,
        threshold=request.app.state.threshold,
        cost_ratio_fn_to_fp=request.app.state.cost_ratio,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(
    payload: ApplicantRequest,
    request: Request,
    top_k: int = Query(default=5, ge=1, le=10, description="Number of top SHAP reason factors to return."),
) -> PredictionResponse:
    if not getattr(request.app.state, "model_loaded", False):
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")

    raw_df = payload.to_raw_dataframe()
    prob = float(request.app.state.pipeline.predict_proba(raw_df)[0, 1])
    threshold = float(request.app.state.threshold)
    decision = "REJECT" if prob >= threshold else "APPROVE"
    risk_tier = _compute_risk_tier(prob, threshold)

    explanation = request.app.state.explainer.explain_applicant(raw_df, top_k=top_k)
    reasons = [ReasonFactor(**item) for item in explanation["top_reasons"]]

    return PredictionResponse(
        probability_of_default=round(prob, 6),
        decision=decision,
        risk_tier=risk_tier,
        threshold_used=threshold,
        top_reasons=reasons,
        explanation_note=explanation["explanation_note"],
    )
