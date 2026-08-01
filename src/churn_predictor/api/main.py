"""
FastAPI service for churn prediction. Run with:

    uv run uvicorn churn_predictor.api.main:app --reload
"""

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from churn_predictor.config import settings
from churn_predictor.models.train import train_model

app = FastAPI(title="Churn Predictor", version="0.1.0")

_model_bundle = None


def get_model_bundle():
    global _model_bundle
    if _model_bundle is None:
        if not settings.model_artifact_path.exists():
            # Train on first use if no artifact exists yet, so the API works
            # out of the box without a separate manual training step.
            train_model()
        _model_bundle = joblib.load(settings.model_artifact_path)
    return _model_bundle


class ChurnRequest(BaseModel):
    tenure_months: int = Field(..., ge=0, le=600)
    avg_weekly_watch_hours: float = Field(..., ge=0)
    logins_last_30_days: int = Field(..., ge=0)
    support_tickets_last_90_days: int = Field(..., ge=0)
    monthly_price: float = Field(..., ge=0)


class ChurnResponse(BaseModel):
    churn_probability: float
    at_risk: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=ChurnResponse)
def predict(request: ChurnRequest) -> ChurnResponse:
    bundle = get_model_bundle()
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    row = pd.DataFrame([request.model_dump()])[feature_columns]
    probability = float(model.predict_proba(row)[0, 1])

    return ChurnResponse(churn_probability=probability, at_risk=probability >= 0.5)
