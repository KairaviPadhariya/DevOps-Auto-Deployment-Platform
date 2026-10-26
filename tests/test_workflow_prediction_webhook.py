import hashlib
import hmac
import json
import sqlite3
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from webhook_service import app as webhook_module


def _setup(monkeypatch, tmp_path):
    db = tmp_path / "platform.db"
    conn = sqlite3.connect(db)
    conn.executescript((ROOT / "db" / "schema.sql").read_text(encoding="utf-8"))
    conn.execute("INSERT INTO repositories(name,github_url,webhook_secret) VALUES(?,?,?)",
                 ("demo", "https://github.com/demo/repo.git", "secret"))
    conn.commit()
    conn.close()
    monkeypatch.setattr(webhook_module, "DB_PATH", str(db))
    monkeypatch.setenv("ML_SERVICE_URL", "http://ml-service:8002")
    from unittest.mock import Mock
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"predicted_failure_probability": 0.42, "predicted_failure": False,
                                  "risk_level": "medium", "classification_threshold": 0.5,
                                  "model_version": "random_forest:abc", "prediction_timestamp": "2026-10-22T00:00:00Z"}
    post = Mock(return_value=response)
    monkeypatch.setattr(webhook_module.requests, "post", post)
    schema_response = Mock()
    schema_response.raise_for_status.return_value = None
    schema_response.json.return_value = {"numeric_features": ["files_changed", "insertions", "commit_message_length"], "categorical_features": ["event"]}
    monkeypatch.setattr(webhook_module.requests, "get", Mock(return_value=schema_response))
    return db, post


def _send(client, event, action, run, secret="secret"):
    payload = {"action": action, "repository": {"clone_url": "https://github.com/demo/repo.git"}, "workflow_run": run}
    body = json.dumps(payload).encode()
    signature = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return client.post("/webhook/github", content=body, headers={"content-type": "application/json",
        "X-Hub-Signature-256": signature, "X-GitHub-Event": event})


def test_requested_event_records_shadow_prediction_without_pipeline(monkeypatch, tmp_path):
    from unittest.mock import Mock
    db, post = _setup(monkeypatch, tmp_path)
    pipeline = Mock()
    monkeypatch.setattr(webhook_module, "run_pipeline", pipeline)
    client = TestClient(webhook_module.app)
    response = _send(client, "workflow_run", "requested", {"id": 123, "run_attempt": 1,
        "head_sha": "abc", "name": "CI", "event": "push", "head_commit": {"message": "hello"}})
    assert response.status_code == 200 and response.json()["shadow_mode"] is True
    pipeline.assert_not_called()
    sent_features = post.call_args.kwargs["json"]["features"]
    assert sent_features["event"] == "push"
    assert sent_features["commit_message_length"] == 5
    assert "conclusion" not in sent_features and "status" not in sent_features
    conn = sqlite3.connect(db)
    record = conn.execute("SELECT prediction_status,predicted_failure_probability,actual_conclusion FROM workflow_predictions").fetchone()
    conn.close()
    assert record == ("predicted", 0.42, None)


def test_completed_event_records_actual_separately(monkeypatch, tmp_path):
    db, _ = _setup(monkeypatch, tmp_path)
    client = TestClient(webhook_module.app)
    run = {"id": 123, "run_attempt": 1, "head_sha": "abc", "name": "CI", "event": "push"}
    _send(client, "workflow_run", "requested", run)
    response = _send(client, "workflow_run", "completed", {**run, "conclusion": "failure"})
    assert response.status_code == 200
    conn = sqlite3.connect(db)
    record = conn.execute("SELECT prediction_status,predicted_failure_probability,actual_conclusion FROM workflow_predictions").fetchone()
    conn.close()
    assert record == ("predicted", 0.42, "failure")


def test_in_progress_event_supports_rerun_attempt(monkeypatch, tmp_path):
    db, post = _setup(monkeypatch, tmp_path)
    client = TestClient(webhook_module.app)
    response = _send(client, "workflow_run", "in_progress", {"id": 126, "run_attempt": 2,
        "head_sha": "jkl", "event": "push"})
    assert response.status_code == 200
    assert post.call_count == 1
    conn = sqlite3.connect(db)
    record = conn.execute("SELECT run_attempt,prediction_source FROM workflow_predictions").fetchone()
    conn.close()
    assert record == (2, "in_progress_fallback")


def test_ml_failure_is_recorded_and_webhook_acknowledged(monkeypatch, tmp_path):
    from unittest.mock import Mock
    db, _ = _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(webhook_module.requests, "post", Mock(side_effect=webhook_module.requests.RequestException("offline")))
    response = _send(TestClient(webhook_module.app), "workflow_run", "requested",
        {"id": 124, "head_sha": "def", "event": "push"})
    assert response.status_code == 200 and response.json()["status"] == "unavailable"
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT prediction_status FROM workflow_predictions").fetchone()[0] == "unavailable"
    conn.close()


def test_predictions_dashboard_exposes_prediction_and_actual_columns(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    client = TestClient(webhook_module.app)
    _send(client, "workflow_run", "requested", {"id": 125, "head_sha": "ghi", "event": "push"})
    page = client.get("/predictions/dashboard")
    assert page.status_code == 200
    assert "Failure probability" in page.text and "Actual conclusion" in page.text
