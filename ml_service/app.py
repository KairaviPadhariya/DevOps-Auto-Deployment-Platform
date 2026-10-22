"""API for pre-run workflow failure risk predictions."""
import logging
import json
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from risk_model import RiskModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ml_service")
app = FastAPI(title="Workflow Failure Risk Service", version="1.0.0")
try:
    predictor = RiskModel()
    model_error = None
except Exception as exc:  # readiness reports unavailable; never fabricate a fallback score
    predictor = None
    model_error = str(exc)
    logger.error(json.dumps({"service": "ml_service", "event": "model_load_failed", "error": str(exc)}))


class PredictionRequest(BaseModel):
    features: dict = Field(..., description="Only the verified pre-run schema features")


@app.get("/health")
def health():
    return {"status": "healthy" if predictor else "degraded", "model_loaded": predictor is not None,
            "model_version": predictor.model_version if predictor else None,
            "error": model_error if predictor is None else None}


@app.get("/schema")
def feature_schema():
    if predictor is None:
        raise HTTPException(status_code=503, detail="model unavailable")
    return {"features": predictor.feature_names, "numeric_features": predictor.numeric,
            "categorical_features": predictor.categorical, "model_version": predictor.model_version}


@app.post("/predict-risk")
def predict_risk(request: PredictionRequest):
    if predictor is None:
        raise HTTPException(status_code=503, detail="model unavailable")
    try:
        result = predictor.predict(request.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["prediction_timestamp"] = datetime.now(timezone.utc).isoformat()
    logger.info(json.dumps({"service": "ml_service", "event": "prediction_generated",
                            "model_version": predictor.model_version, "risk_level": result["risk_level"],
                            "prediction_timestamp": result["prediction_timestamp"]}, sort_keys=True))
    return result
