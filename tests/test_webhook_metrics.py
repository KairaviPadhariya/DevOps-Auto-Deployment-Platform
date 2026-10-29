"""
Week 7 — Tests for /metrics instrumentation and existing endpoints.
Run: python3 -m pytest tests/test_webhook_metrics.py -v
"""
import os
import sys
import pytest

# Ensure project root is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from webhook_service.app import app


@pytest.fixture
def client():
    return TestClient(app)


class TestMetricsEndpoint:
    """Tests for the /metrics Prometheus endpoint."""

    def test_metrics_endpoint_returns_200(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200

    def test_metrics_content_type(self, client):
        resp = client.get("/metrics")
        # Prometheus text format content type
        assert "text/plain" in resp.headers["content-type"] or \
               "text/plain" in resp.headers.get("content-type", "")

    def test_metrics_contains_request_counter(self, client):
        # Make a request first so the counter has data
        client.get("/health")
        resp = client.get("/metrics")
        body = resp.text
        assert "http_requests_total" in body

    def test_metrics_contains_duration_histogram(self, client):
        client.get("/health")
        resp = client.get("/metrics")
        body = resp.text
        assert "http_request_duration_seconds" in body
        assert "http_request_duration_seconds_bucket" in body

    def test_metrics_has_method_label(self, client):
        client.get("/health")
        resp = client.get("/metrics")
        body = resp.text
        assert 'method="GET"' in body

    def test_metrics_has_endpoint_label(self, client):
        client.get("/health")
        resp = client.get("/metrics")
        body = resp.text
        assert 'endpoint="/health"' in body

    def test_metrics_has_status_label(self, client):
        client.get("/health")
        resp = client.get("/metrics")
        body = resp.text
        assert 'status="200"' in body

    def test_metrics_does_not_instrument_itself(self, client):
        """The /metrics endpoint should not create a label for itself."""
        # Hit /metrics several times
        for _ in range(3):
            client.get("/metrics")
        resp = client.get("/metrics")
        body = resp.text
        # Should NOT have endpoint="/metrics" in the request counter
        assert 'endpoint="/metrics"' not in body


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_response_body(self, client):
        resp = client.get("/health")
        assert resp.json() == {"status": "healthy"}


class TestRootEndpoint:
    def test_root_returns_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200

    def test_root_lists_endpoints(self, client):
        resp = client.get("/")
        data = resp.json()
        assert "endpoints" in data
        assert "/metrics" in data["endpoints"]
        assert "/webhook/github" in data["endpoints"]


class TestWebhookEndpoint:
    def test_webhook_missing_repo_returns_404(self, client):
        """Posting to webhook with an unknown repo URL should return 404."""
        resp = client.post("/webhook/github", json={
            "repository": {"clone_url": "https://github.com/nonexistent/repo.git"},
            "after": "abc123",
        })
        assert resp.status_code == 404

    def test_webhook_metrics_recorded_on_error(self, client):
        """Even failed requests should be counted in metrics."""
        client.post("/webhook/github", json={
            "repository": {"clone_url": "https://github.com/nonexistent/repo.git"},
            "after": "abc123",
        })
        resp = client.get("/metrics")
        body = resp.text
        assert 'endpoint="/webhook/github"' in body
        assert 'status="404"' in body


class TestAnomalyDetector:
    """Tests for the anomaly detector's is_anomalous function."""

    def test_healthy_metrics(self):
        from monitoring_service.anomaly_detector import is_anomalous
        # Simulate a healthy metric row
        healthy = {
            "cpu_usage": 0.05,
            "memory_usage": 50_000_000,  # 50MB
            "error_rate": 0.01,
            "latency_ms": 100.0,
        }
        reasons = is_anomalous(healthy)
        assert reasons == [], f"Expected no anomaly, got: {reasons}"

    def test_high_error_rate(self):
        from monitoring_service.anomaly_detector import is_anomalous
        anomalous = {
            "cpu_usage": 0.05,
            "memory_usage": 50_000_000,
            "error_rate": 0.25,  # 25% > 5% threshold
            "latency_ms": 100.0,
        }
        reasons = is_anomalous(anomalous)
        assert len(reasons) > 0
        assert any("error_rate" in r for r in reasons)

    def test_high_latency(self):
        from monitoring_service.anomaly_detector import is_anomalous
        anomalous = {
            "cpu_usage": 0.05,
            "memory_usage": 50_000_000,
            "error_rate": 0.0,
            "latency_ms": 2500.0,  # 2.5s > 1s threshold
        }
        reasons = is_anomalous(anomalous)
        assert len(reasons) > 0
        assert any("latency_ms" in r for r in reasons)

    def test_high_cpu(self):
        from monitoring_service.anomaly_detector import is_anomalous
        anomalous = {
            "cpu_usage": 1.5,  # > 0.9 threshold
            "memory_usage": 50_000_000,
            "error_rate": 0.0,
            "latency_ms": 100.0,
        }
        reasons = is_anomalous(anomalous)
        assert any("cpu_usage" in r for r in reasons)

    def test_high_memory(self):
        from monitoring_service.anomaly_detector import is_anomalous
        anomalous = {
            "cpu_usage": 0.05,
            "memory_usage": 500_000_000,  # ~500MB > 250MB threshold
            "error_rate": 0.0,
            "latency_ms": 100.0,
        }
        reasons = is_anomalous(anomalous)
        assert any("memory_usage" in r for r in reasons)

    def test_multiple_anomalies(self):
        from monitoring_service.anomaly_detector import is_anomalous
        anomalous = {
            "cpu_usage": 1.5,
            "memory_usage": 500_000_000,
            "error_rate": 0.25,
            "latency_ms": 2500.0,
        }
        reasons = is_anomalous(anomalous)
        assert len(reasons) == 4

    def test_none_values_not_flagged(self):
        from monitoring_service.anomaly_detector import is_anomalous
        row = {
            "cpu_usage": None,
            "memory_usage": None,
            "error_rate": None,
            "latency_ms": None,
        }
        reasons = is_anomalous(row)
        assert reasons == []

    def test_zero_values_not_flagged(self):
        from monitoring_service.anomaly_detector import is_anomalous
        row = {
            "cpu_usage": 0.0,
            "memory_usage": 0.0,
            "error_rate": 0.0,
            "latency_ms": 0.0,
        }
        reasons = is_anomalous(row)
        assert reasons == []


class TestRollbackExecution:
    """Tests for rollback events and database updates upon anomaly detection."""

    def test_rollback_event_recording(self, tmp_path, monkeypatch):
        import sqlite3
        from unittest.mock import patch, MagicMock

        # Create temporary database with schema
        db_file = str(tmp_path / "test_platform.db")
        conn = sqlite3.connect(db_file)
        cur = conn.cursor()
        cur.executescript("""
            CREATE TABLE repositories (id INTEGER PRIMARY KEY, name TEXT, k8s_namespace TEXT);
            CREATE TABLE pipeline_runs (id INTEGER PRIMARY KEY, repository_id INTEGER);
            CREATE TABLE deployments (id INTEGER PRIMARY KEY, pipeline_run_id INTEGER, status TEXT, deployed_at TEXT, image_tag TEXT);
            CREATE TABLE metrics (id INTEGER PRIMARY KEY, deployment_id INTEGER, cpu_usage REAL, memory_usage REAL, error_rate REAL, latency_ms REAL, recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE rollback_events (id INTEGER PRIMARY KEY, deployment_id INTEGER, triggered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, trigger_type TEXT, triggered_by TEXT, reason TEXT, duration_sec REAL);
            
            INSERT INTO repositories VALUES (1, 'demo-app', 'demo-ns');
            INSERT INTO pipeline_runs VALUES (1, 1);
            INSERT INTO deployments VALUES (1, 1, 'live', datetime('now'), 'demo-app:v1');
            INSERT INTO metrics (deployment_id, cpu_usage, memory_usage, error_rate, latency_ms)
            VALUES (1, 0.95, 300000000, 0.10, 1500.0);
        """)
        conn.commit()
        conn.close()

        monkeypatch.setenv("DB_PATH", db_file)
        monkeypatch.setenv("CHECK_INTERVAL_SEC", "1")

        with patch("monitoring_service.anomaly_detector.rollback_deployment") as mock_rollback, \
             patch("time.sleep", side_effect=InterruptedError("stop loop")):
            from monitoring_service import anomaly_detector
            anomaly_detector.DB_PATH = db_file
            anomaly_detector._rolled_back_ids.clear()
            
            try:
                anomaly_detector.run_forever()
            except InterruptedError:
                pass

            # Check rollback was called
            mock_rollback.assert_called_once_with("demo-ns", "demo-app")

            # Check DB was updated
            conn = sqlite3.connect(db_file)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            dep = cur.execute("SELECT status FROM deployments WHERE id = 1").fetchone()
            assert dep["status"] == "rolled_back"

            event = cur.execute("SELECT * FROM rollback_events WHERE deployment_id = 1").fetchone()
            assert event is not None
            assert event["trigger_type"] == "anomaly_detected"
            assert event["triggered_by"] == "system"
            assert "cpu_usage" in event["reason"]
            conn.close()

