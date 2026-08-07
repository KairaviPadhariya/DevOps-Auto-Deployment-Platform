"""
ML Risk Prediction Service — Phase 3
Serves the trained risk model behind a small REST API.

Run: uvicorn app:app --reload --port 8002
"""
import os

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ML Risk Service")

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
FEATURE_ORDER = [
    "lines_added", "lines_deleted", "files_changed",
    "build_time_sec", "test_pass_rate", "commit_message_length",
]

_model = None
if os.path.exists(MODEL_PATH):
    _model = joblib.load(MODEL_PATH)


class RiskFeatures(BaseModel):
    lines_added: float
    lines_deleted: float
    files_changed: float
    build_time_sec: float
    test_pass_rate: float
    commit_message_length: float


@app.post("/predict-risk")
def predict_risk(features: RiskFeatures):
    if _model is None:
        # No trained model yet — return a safe default so the pipeline
        # still functions during early development.
        return {"risk_score": 0.5, "explanation": {"note": "model not trained yet"}}

    x = np.array([[getattr(features, f) for f in FEATURE_ORDER]])
    risk_score = float(_model.predict_proba(x)[0][1])  # probability of "fail" class

    explanation = {}
    if hasattr(_model, "feature_importances_"):
        explanation = dict(zip(FEATURE_ORDER, _model.feature_importances_.tolist()))
    elif hasattr(_model, "coef_"):
        explanation = dict(zip(FEATURE_ORDER, _model.coef_[0].tolist()))

    return {"risk_score": round(risk_score, 4), "explanation": explanation}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}
