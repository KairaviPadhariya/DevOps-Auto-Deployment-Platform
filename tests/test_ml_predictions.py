import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml_service"))
from risk_model import RiskModel


class FakeModel:
    classes_ = [0, 1]
    feature_names_in_ = ["files_changed", "event"]

    def predict_proba(self, frame):
        self.frame = frame
        return [[0.25, 0.75]]


@pytest.fixture
def predictor():
    schema = {"features": {"numeric": [{"name": "files_changed"}, {"name": "insertions"}],
                           "categorical": [{"name": "event"}]}}
    metrics = {"selected_model": "test", "dataset": {"sha256": "1234567890123"},
               "threshold_for_reported_classification_metrics": 0.5}
    return RiskModel(FakeModel(), schema, metrics)


def test_valid_input_returns_probability_and_risk(predictor):
    result = predictor.predict({"files_changed": 3, "event": "push"})
    assert result["predicted_failure_probability"] == 0.75
    assert result["predicted_failure"] is True
    assert result["risk_level"] == "high"
    assert result["model_version"] == "test:123456789012"


def test_missing_git_feature_is_null_for_training_imputer(predictor):
    result = predictor.predict({"event": "push"})
    assert predictor.model.frame.loc[0, "files_changed"] is None
    assert result["missing_features"] == ["files_changed"]


@pytest.mark.parametrize("features", [
    {"event": "push", "status": "completed"},
    {"event": "push", "files_changed": float("nan")},
    {"event": "push", "files_changed": True},
    {"files_changed": 1},
])
def test_invalid_features_rejected(predictor, features):
    with pytest.raises(ValueError):
        predictor.predict(features)


def test_configurable_risk_edges():
    schema = {"features": {"numeric": [{"name": "files_changed"}], "categorical": [{"name": "event"}]}}
    metrics = {"selected_model": "test", "dataset": {}, "threshold_for_reported_classification_metrics": 0.5}
    model = FakeModel()
    low = RiskModel(model, schema, metrics, low_risk_max=0.25, medium_risk_max=0.75)
    model.predict_proba = lambda frame: [[0.75, 0.25]]
    assert low.predict({"event": "push"})["risk_level"] == "medium"
    model.predict_proba = lambda frame: [[0.2, 0.8]]
    assert low.predict({"event": "push"})["risk_level"] == "high"
    model.predict_proba = lambda frame: [[0.9, 0.1]]
    assert low.predict({"event": "push"})["risk_level"] == "low"


def test_classification_threshold_is_configurable(predictor):
    predictor.threshold = 0.8
    assert predictor.predict({"event": "push"})["predicted_failure"] is False
    predictor.threshold = 0.75
    assert predictor.predict({"event": "push"})["predicted_failure"] is True


def test_threshold_configuration_validation(predictor):
    with pytest.raises(ValueError):
        RiskModel(predictor.model, predictor.schema, predictor.metrics, low_risk_max=0.8, medium_risk_max=0.7)


def test_probability_outside_unit_range_is_rejected(predictor):
    predictor.model.predict_proba = lambda frame: [[-0.1, 1.1]]
    with pytest.raises(RuntimeError, match="invalid probability"):
        predictor.predict({"event": "push"})


def test_artifact_loads_and_predicts_in_current_runtime():
    live = RiskModel()
    schema = json.loads((ROOT / "ml_service" / "models" / "feature_schema.json").read_text(encoding="utf-8"))
    schema_names = {item["name"] for group in schema["features"].values() for item in group}
    assert set(live.feature_names) == schema_names
    row = {name: None for name in live.numeric}
    row["event"] = "push"
    result = live.predict(row)
    assert 0 <= result["predicted_failure_probability"] <= 1


def test_model_loading_failure_is_visible(monkeypatch, tmp_path):
    import risk_model as module
    monkeypatch.setattr(module, "MODEL_PATH", tmp_path / "missing.joblib")
    with pytest.raises(FileNotFoundError):
        RiskModel()


def test_api_valid_invalid_and_unavailable_model(monkeypatch):
    from fastapi.testclient import TestClient
    import app as ml_app
    live = RiskModel(FakeModel(), {"features": {"numeric": [{"name": "files_changed"}],
                                        "categorical": [{"name": "event"}]}},
                     {"selected_model": "test", "dataset": {},
                      "threshold_for_reported_classification_metrics": 0.5})
    monkeypatch.setattr(ml_app, "predictor", live)
    client = TestClient(ml_app.app)
    assert client.post("/predict-risk", json={"features": {"event": "push"}}).status_code == 200
    assert client.post("/predict-risk", json={"features": {"event": "push", "status": "completed"}}).status_code == 422
    monkeypatch.setattr(ml_app, "predictor", None)
    assert client.post("/predict-risk", json={"features": {"event": "push"}}).status_code == 503
