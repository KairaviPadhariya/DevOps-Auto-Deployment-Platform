"""
Phase 6 — Comprehensive tests for all new platform features.
Tests: risk gate, ML-down fallback, skipped tests, 'blocked' status,
rollback_to_deployment, anomaly rollback success/failure paths,
contributions output, branch filtering, ADMIN_SECRET enforcement.
"""
import hashlib
import hmac
import json
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ml_service"))

from fastapi.testclient import TestClient
import webhook_service.app as webhook_module

SCHEMA_SQL = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")


# ─── Helpers ──────────────────────────────────────────────────────────────

def _make_db(tmp_path, *, add_repo=True, webhook_secret="test-secret"):
    """Create a fresh DB from schema.sql with optional test repository."""
    db = tmp_path / "platform.db"
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA_SQL)
    repo_id = None
    if add_repo:
        cur = conn.execute(
            "INSERT INTO repositories (name, github_url, webhook_secret, has_dockerfile, k8s_namespace) "
            "VALUES (?, ?, ?, 1, ?)",
            ("demo-app", "https://github.com/demo/repo.git", webhook_secret, "demo-ns"),
        )
        repo_id = cur.lastrowid
    conn.commit()
    conn.close()
    return str(db), repo_id


def _client(monkeypatch, db_path):
    monkeypatch.setattr(webhook_module, "DB_PATH", db_path)
    return TestClient(webhook_module.app)


def _sign(payload_bytes, secret):
    return "sha256=" + hmac.new(secret.encode(), payload_bytes, hashlib.sha256).hexdigest()


def _push_payload(*, after="a" * 40, ref="refs/heads/main", default_branch="main",
                  clone_url="https://github.com/demo/repo.git", message="fix: things"):
    return {
        "ref": ref,
        "after": after,
        "repository": {
            "clone_url": clone_url,
            "default_branch": default_branch,
        },
        "head_commit": {"message": message},
    }


def _send_push(client, payload, secret="test-secret"):
    body = json.dumps(payload).encode()
    sig = _sign(body, secret)
    return client.post("/webhook/github", content=body, headers={
        "Content-Type": "application/json",
        "X-Hub-Signature-256": sig,
        "X-GitHub-Event": "push",
    })


# ═══════════════════════════════════════════════════════════════════════════
# Phase 1 — Branch filtering & ADMIN_SECRET enforcement
# ═══════════════════════════════════════════════════════════════════════════

class TestBranchFiltering:
    """Pushes to non-default branches and branch deletions must be ignored."""

    def test_push_to_default_branch_accepted(self, tmp_path, monkeypatch):
        db, repo_id = _make_db(tmp_path)
        monkeypatch.setattr(webhook_module, "run_pipeline", Mock())
        client = _client(monkeypatch, db)
        resp = _send_push(client, _push_payload())
        assert resp.status_code == 200
        assert resp.json()["status"] == "accepted"

    def test_push_to_non_default_branch_ignored(self, tmp_path, monkeypatch):
        db, repo_id = _make_db(tmp_path)
        client = _client(monkeypatch, db)
        resp = _send_push(client, _push_payload(ref="refs/heads/feature-x", default_branch="main"))
        assert resp.status_code == 200
        assert resp.json()["status"] == "ignored"
        assert "non-default branch" in resp.json()["reason"]

    def test_branch_deletion_push_ignored(self, tmp_path, monkeypatch):
        db, repo_id = _make_db(tmp_path)
        client = _client(monkeypatch, db)
        resp = _send_push(client, _push_payload(after="0" * 40))
        assert resp.status_code == 200
        assert resp.json()["status"] == "ignored"
        assert "branch deletion" in resp.json()["reason"]


class TestAdminSecretEnforcement:
    """Manual rollback requires ADMIN_SECRET in header; no query param."""

    def _add_deployment(self, db_path, repo_id):
        conn = sqlite3.connect(db_path)
        cur = conn.execute(
            "INSERT INTO pipeline_runs (repository_id, commit_sha, build_status) VALUES (?, ?, 'passed')",
            (repo_id, "b" * 40),
        )
        run_id = cur.lastrowid
        cur2 = conn.execute(
            "INSERT INTO deployments (pipeline_run_id, status, image_tag, environment) VALUES (?, 'live', 'img:v1', 'development')",
            (run_id,),
        )
        dep_id = cur2.lastrowid
        conn.commit()
        conn.close()
        return dep_id

    def test_rollback_no_admin_secret_env_returns_500(self, tmp_path, monkeypatch):
        db, repo_id = _make_db(tmp_path)
        dep_id = self._add_deployment(db, repo_id)
        monkeypatch.delenv("ADMIN_SECRET", raising=False)
        client = _client(monkeypatch, db)
        resp = client.post(f"/deployments/{dep_id}/rollback", headers={"X-Admin-Secret": "anything"})
        assert resp.status_code == 500
        assert "not configured" in resp.json()["detail"]

    def test_rollback_valid_admin_secret_succeeds(self, tmp_path, monkeypatch):
        db, repo_id = _make_db(tmp_path)
        dep_id = self._add_deployment(db, repo_id)
        monkeypatch.setenv("ADMIN_SECRET", "my-admin-key")
        monkeypatch.setattr(webhook_module, "rollback_to_deployment", Mock(return_value={
            "status": "success", "new_deployment_id": dep_id + 1,
        }))
        client = _client(monkeypatch, db)
        resp = client.post(f"/deployments/{dep_id}/rollback", headers={"X-Admin-Secret": "my-admin-key"})
        assert resp.status_code == 200

    def test_rollback_wrong_secret_returns_401(self, tmp_path, monkeypatch):
        db, repo_id = _make_db(tmp_path)
        dep_id = self._add_deployment(db, repo_id)
        monkeypatch.setenv("ADMIN_SECRET", "real-secret")
        client = _client(monkeypatch, db)
        resp = client.post(f"/deployments/{dep_id}/rollback", headers={"X-Admin-Secret": "wrong"})
        assert resp.status_code == 401

    def test_rollback_webhook_secret_header_also_works(self, tmp_path, monkeypatch):
        db, repo_id = _make_db(tmp_path)
        dep_id = self._add_deployment(db, repo_id)
        monkeypatch.setenv("ADMIN_SECRET", "admin-key")
        monkeypatch.setattr(webhook_module, "rollback_to_deployment", Mock(return_value={
            "status": "success", "new_deployment_id": dep_id + 1,
        }))
        client = _client(monkeypatch, db)
        resp = client.post(f"/deployments/{dep_id}/rollback", headers={"X-Webhook-Secret": "test-secret"})
        assert resp.status_code == 200


# ═══════════════════════════════════════════════════════════════════════════
# Phase 2 — Risk gate, ML fallback, blocked status, skipped tests
# ═══════════════════════════════════════════════════════════════════════════

class TestRiskGate:
    """Pipeline blocks deployment when ML score meets/exceeds threshold."""

    def test_blocked_run_creates_blocked_deployment(self, tmp_path, monkeypatch):
        from pipeline_engine import pipeline
        db, repo_id = _make_db(tmp_path)
        monkeypatch.setattr(pipeline, "DB_PATH", db)
        monkeypatch.setattr(pipeline, "DEMO_MODE", True)

        # Seed a pipeline_run
        conn = sqlite3.connect(db)
        cur = conn.execute(
            "INSERT INTO pipeline_runs (repository_id, commit_sha, build_status) VALUES (?, ?, 'pending')",
            (repo_id, "c" * 40),
        )
        run_id = cur.lastrowid
        conn.commit()
        conn.close()

        # Mock ML to return a HIGH risk score that exceeds threshold
        mock_risk = {
            "probability": 0.85, "threshold": 0.5, "predicted_failure": True,
            "risk_level": "high", "model_version": "test:abc",
            "features": {}, "decision": "blocked",
        }
        monkeypatch.setattr(pipeline, "_predict_deployment_risk", lambda *a, **kw: mock_risk)

        pipeline.run_pipeline(run_id)

        conn = sqlite3.connect(db)
        conn.row_factory = sqlite3.Row
        dep = conn.execute("SELECT * FROM deployments WHERE pipeline_run_id = ?", (run_id,)).fetchone()
        run = conn.execute("SELECT * FROM pipeline_runs WHERE id = ?", (run_id,)).fetchone()
        conn.close()

        assert dep is not None
        assert dep["status"] == "blocked"
        assert run["build_status"] == "failed"
        assert run["risk_score"] == 0.85

    def test_allowed_run_creates_live_deployment(self, tmp_path, monkeypatch):
        from pipeline_engine import pipeline
        db, repo_id = _make_db(tmp_path)
        monkeypatch.setattr(pipeline, "DB_PATH", db)
        monkeypatch.setattr(pipeline, "DEMO_MODE", True)

        conn = sqlite3.connect(db)
        cur = conn.execute(
            "INSERT INTO pipeline_runs (repository_id, commit_sha, build_status) VALUES (?, ?, 'pending')",
            (repo_id, "d" * 40),
        )
        run_id = cur.lastrowid
        conn.commit()
        conn.close()

        mock_risk = {
            "probability": 0.2, "threshold": 0.5, "predicted_failure": False,
            "risk_level": "low", "model_version": "test:abc",
            "features": {}, "decision": "allow",
        }
        monkeypatch.setattr(pipeline, "_predict_deployment_risk", lambda *a, **kw: mock_risk)

        pipeline.run_pipeline(run_id)

        conn = sqlite3.connect(db)
        conn.row_factory = sqlite3.Row
        dep = conn.execute("SELECT * FROM deployments WHERE pipeline_run_id = ?", (run_id,)).fetchone()
        run = conn.execute("SELECT * FROM pipeline_runs WHERE id = ?", (run_id,)).fetchone()
        conn.close()

        assert dep["status"] == "live"
        assert run["build_status"] == "passed"


class TestMLFallback:
    """When ML service is unreachable, pipeline uses fallback score."""

    def test_ml_down_uses_fallback_score(self, tmp_path, monkeypatch):
        from pipeline_engine import pipeline
        import requests as real_requests

        db, repo_id = _make_db(tmp_path)
        monkeypatch.setattr(pipeline, "DB_PATH", db)
        monkeypatch.setattr(pipeline, "DEMO_MODE", True)
        monkeypatch.setattr(pipeline, "FALLBACK_RISK_SCORE", 0.45)

        conn = sqlite3.connect(db)
        cur = conn.execute(
            "INSERT INTO pipeline_runs (repository_id, commit_sha, build_status) VALUES (?, ?, 'pending')",
            (repo_id, "e" * 40),
        )
        run_id = cur.lastrowid
        conn.commit()
        conn.close()

        # Make requests.get and requests.post raise
        monkeypatch.setattr(pipeline.requests, "get", Mock(side_effect=real_requests.ConnectionError("offline")))
        monkeypatch.setattr(pipeline.requests, "post", Mock(side_effect=real_requests.ConnectionError("offline")))

        pipeline.run_pipeline(run_id)

        conn = sqlite3.connect(db)
        conn.row_factory = sqlite3.Row
        run = conn.execute("SELECT * FROM pipeline_runs WHERE id = ?", (run_id,)).fetchone()
        conn.close()

        assert run["risk_score"] == 0.45
        explanation = json.loads(run["risk_explanation"])
        assert explanation.get("ml_unavailable_fallback") is True


class TestBlockedStatus:
    """Runs endpoint must show 'blocked' status and 'Blocked' flag."""

    def test_runs_endpoint_shows_blocked(self, tmp_path, monkeypatch):
        db, repo_id = _make_db(tmp_path)
        client = _client(monkeypatch, db)

        conn = sqlite3.connect(db)
        cur = conn.execute(
            "INSERT INTO pipeline_runs (repository_id, commit_sha, build_status, risk_score, risk_explanation) "
            "VALUES (?, ?, 'failed', 0.9, ?)",
            (repo_id, "f" * 40, json.dumps({"threshold": 0.5, "decision": "blocked", "reason": "High risk"})),
        )
        run_id = cur.lastrowid
        conn.execute(
            "INSERT INTO deployments (pipeline_run_id, status, image_tag) VALUES (?, 'blocked', 'img:blocked')",
            (run_id,),
        )
        conn.commit()
        conn.close()

        resp = client.get(f"/repositories/{repo_id}/runs")
        assert resp.status_code == 200
        run = resp.json()["runs"][0]
        assert run["blocked"] is True
        assert run["deployed"] is False
        assert run["deployment_status"] == "blocked"


class TestSkippedTests:
    """Pipeline must handle pytest exit 5 (no tests) and exit 127 (no pytest)."""

    def test_parse_pytest_pass_rate_all_passed(self):
        from pipeline_engine.pipeline import _parse_pytest_pass_rate
        output = "===== 5 passed in 2.30s ====="
        assert _parse_pytest_pass_rate(output) == 1.0

    def test_parse_pytest_pass_rate_mixed(self):
        from pipeline_engine.pipeline import _parse_pytest_pass_rate
        output = "===== 3 passed, 2 failed in 5.00s ====="
        assert _parse_pytest_pass_rate(output) == 0.6

    def test_parse_pytest_pass_rate_no_tests(self):
        from pipeline_engine.pipeline import _parse_pytest_pass_rate
        output = "no tests ran in 0.00s"
        assert _parse_pytest_pass_rate(output) is None


# ═══════════════════════════════════════════════════════════════════════════
# Phase 3 — Contributions output
# ═══════════════════════════════════════════════════════════════════════════

class TestContributions:
    """ML predict-risk must include feature contributions dict."""

    def test_contributions_returned_from_risk_model(self):
        from risk_model import RiskModel

        class FakeModel:
            classes_ = [0, 1]
            feature_names_in_ = ["files_changed", "event"]
            _call_count = 0

            def predict_proba(self, frame):
                self._call_count += 1
                # First call: base prediction; subsequent: perturbed
                if self._call_count == 1:
                    return [[0.3, 0.7]]
                return [[0.4, 0.6]]  # perturbed → delta = 0.7 - 0.6 = 0.1

        schema = {
            "features": {
                "numeric": [{"name": "files_changed"}],
                "categorical": [{"name": "event"}],
            }
        }
        metrics = {"selected_model": "test", "dataset": {}, "threshold_for_reported_classification_metrics": 0.5}
        model = FakeModel()
        predictor = RiskModel(model, schema, metrics)
        result = predictor.predict({"files_changed": 10, "event": "push"})

        assert "contributions" in result
        assert isinstance(result["contributions"], dict)
        # files_changed had value 10, perturbed to None → delta should be 0.1
        assert "files_changed" in result["contributions"]
        assert abs(result["contributions"]["files_changed"] - 0.1) < 0.001

    def test_contributions_empty_when_all_features_null(self):
        from risk_model import RiskModel

        class FakeModel:
            classes_ = [0, 1]
            feature_names_in_ = ["files_changed", "event"]

            def predict_proba(self, frame):
                return [[0.5, 0.5]]

        schema = {"features": {"numeric": [{"name": "files_changed"}], "categorical": [{"name": "event"}]}}
        metrics = {"selected_model": "test", "dataset": {}, "threshold_for_reported_classification_metrics": 0.5}
        predictor = RiskModel(FakeModel(), schema, metrics)
        result = predictor.predict({"event": "push"})  # files_changed is None

        assert result["contributions"] == {}

    def test_api_predict_risk_includes_contributions(self, monkeypatch):
        from risk_model import RiskModel
        import app as ml_app

        class FakeModel:
            classes_ = [0, 1]
            feature_names_in_ = ["files_changed", "event"]

            def predict_proba(self, frame):
                return [[0.3, 0.7]]

        schema = {"features": {"numeric": [{"name": "files_changed"}], "categorical": [{"name": "event"}]}}
        metrics = {"selected_model": "test", "dataset": {}, "threshold_for_reported_classification_metrics": 0.5}
        predictor = RiskModel(FakeModel(), schema, metrics)
        monkeypatch.setattr(ml_app, "predictor", predictor)
        client = TestClient(ml_app.app)
        resp = client.post("/predict-risk", json={"features": {"files_changed": 5, "event": "push"}})
        assert resp.status_code == 200
        data = resp.json()
        assert "contributions" in data


# ═══════════════════════════════════════════════════════════════════════════
# Phase 4 — Anomaly rollback success/failure paths
# ═══════════════════════════════════════════════════════════════════════════

class TestAnomalyRollback:
    """Anomaly detector with retry logic and duration_sec tracking."""

    def _make_anomaly_db(self, tmp_path):
        db_file = str(tmp_path / "test.db")
        conn = sqlite3.connect(db_file)
        conn.executescript(SCHEMA_SQL)
        conn.execute("INSERT INTO repositories VALUES (1, 'demo', 'https://github.com/demo/repo.git', 'secret', 1, 'demo-ns', datetime('now'))")
        conn.execute("INSERT INTO pipeline_runs (id, repository_id, commit_sha) VALUES (1, 1, 'aaa')")
        conn.execute("INSERT INTO deployments (id, pipeline_run_id, status, image_tag) VALUES (1, 1, 'live', 'demo:v1')")
        conn.execute(
            "INSERT INTO metrics (deployment_id, cpu_usage, memory_usage, error_rate, latency_ms) "
            "VALUES (1, 1.5, 500000000, 0.25, 2500)"
        )
        conn.commit()
        conn.close()
        return db_file

    def test_successful_rollback_marks_rolled_back(self, tmp_path, monkeypatch):
        db_file = self._make_anomaly_db(tmp_path)
        monkeypatch.setenv("DB_PATH", db_file)
        monkeypatch.setenv("CHECK_INTERVAL_SEC", "1")

        with patch("monitoring_service.anomaly_detector.rollback_deployment") as mock_rb, \
             patch("time.sleep", side_effect=InterruptedError("stop")):
            from monitoring_service import anomaly_detector
            anomaly_detector.DB_PATH = db_file
            anomaly_detector._rolled_back_ids.clear()

            try:
                anomaly_detector.run_forever()
            except InterruptedError:
                pass

            mock_rb.assert_called_once()

        conn = sqlite3.connect(db_file)
        conn.row_factory = sqlite3.Row
        dep = conn.execute("SELECT status FROM deployments WHERE id = 1").fetchone()
        event = conn.execute("SELECT * FROM rollback_events WHERE deployment_id = 1").fetchone()
        conn.close()

        assert dep["status"] == "rolled_back"
        assert event is not None
        assert event["trigger_type"] == "anomaly_detected"
        assert event["duration_sec"] is not None
        assert event["duration_sec"] >= 0

    def test_failed_rollback_does_not_change_deployment_status(self, tmp_path, monkeypatch):
        db_file = self._make_anomaly_db(tmp_path)
        monkeypatch.setenv("DB_PATH", db_file)
        monkeypatch.setenv("CHECK_INTERVAL_SEC", "1")

        with patch("monitoring_service.anomaly_detector.rollback_deployment", side_effect=RuntimeError("kubectl failed")), \
             patch("time.sleep", side_effect=[None, None, None, InterruptedError("stop")]):
            from monitoring_service import anomaly_detector
            anomaly_detector.DB_PATH = db_file
            anomaly_detector._rolled_back_ids.clear()

            try:
                anomaly_detector.run_forever()
            except InterruptedError:
                pass

        conn = sqlite3.connect(db_file)
        conn.row_factory = sqlite3.Row
        dep = conn.execute("SELECT status FROM deployments WHERE id = 1").fetchone()
        event = conn.execute("SELECT * FROM rollback_events WHERE deployment_id = 1").fetchone()
        conn.close()

        # FR13: on failure, status stays 'live' but rollback_event is recorded with failure reason
        assert dep["status"] == "live"
        assert event is not None
        assert "ROLLBACK_FAILED" in event["reason"]
        assert event["duration_sec"] is not None


# ═══════════════════════════════════════════════════════════════════════════
# Rollback to specific deployment
# ═══════════════════════════════════════════════════════════════════════════

class TestRollbackToDeployment:
    """rollback_to_deployment function validates inputs and records events."""

    def _setup_db(self, tmp_path):
        db_file = str(tmp_path / "platform.db")
        conn = sqlite3.connect(db_file)
        conn.executescript(SCHEMA_SQL)
        conn.execute(
            "INSERT INTO repositories (name, github_url, webhook_secret, has_dockerfile, k8s_namespace) "
            "VALUES ('app', 'https://github.com/owner/app.git', 'secret', 1, 'app-ns')"
        )
        conn.execute(
            "INSERT INTO pipeline_runs (repository_id, commit_sha) VALUES (1, 'abc12345')"
        )
        conn.execute(
            "INSERT INTO deployments (pipeline_run_id, status, image_tag, environment) "
            "VALUES (1, 'live', 'app:abc12345', 'development')"
        )
        conn.commit()
        conn.close()
        return db_file

    def test_rollback_to_deployment_success(self, tmp_path, monkeypatch):
        from pipeline_engine.pipeline import rollback_to_deployment
        db_file = self._setup_db(tmp_path)
        monkeypatch.setattr("pipeline_engine.pipeline.DEMO_MODE", True)

        result = rollback_to_deployment(1, db_path=db_file, triggered_by="manual_api", reason="test rollback")

        assert result["status"] == "success"
        assert result["image_tag"] == "app:abc12345"

        conn = sqlite3.connect(db_file)
        conn.row_factory = sqlite3.Row
        event = conn.execute("SELECT * FROM rollback_events WHERE deployment_id = 1").fetchone()
        conn.close()
        assert event["trigger_type"] == "manual_api"

    def test_real_rollback_uses_kubernetes_for_image_availability(self, tmp_path, monkeypatch):
        from pipeline_engine.pipeline import rollback_to_deployment
        db_file = self._setup_db(tmp_path)
        rollback_calls = []

        def unexpected_host_image_check(*args):
            raise AssertionError("host Docker check must not run")

        monkeypatch.setattr("pipeline_engine.pipeline.DEMO_MODE", False)
        monkeypatch.setattr(
            "pipeline_engine.pipeline.k8s_deploy.check_image_available",
            unexpected_host_image_check,
        )
        monkeypatch.setattr(
            "pipeline_engine.pipeline.k8s_deploy.rollback_to_image",
            lambda namespace, app_name, image_tag: rollback_calls.append(
                (namespace, app_name, image_tag)
            ),
        )

        result = rollback_to_deployment(1, db_path=db_file, triggered_by="manual_api")

        assert result["status"] == "success"
        assert rollback_calls == [("app-ns", "app", "app:abc12345")]

    def test_rollback_rejects_never_live_deployment(self, tmp_path, monkeypatch):
        from pipeline_engine.pipeline import rollback_to_deployment
        db_file = self._setup_db(tmp_path)

        conn = sqlite3.connect(db_file)
        conn.execute("UPDATE deployments SET status = 'failed' WHERE id = 1")
        conn.commit()
        conn.close()

        with pytest.raises(ValueError, match="never became live"):
            rollback_to_deployment(1, db_path=db_file)

    def test_rollback_rejects_latest_tag(self, tmp_path, monkeypatch):
        from pipeline_engine.pipeline import rollback_to_deployment
        db_file = self._setup_db(tmp_path)

        conn = sqlite3.connect(db_file)
        conn.execute("UPDATE deployments SET image_tag = 'app:latest' WHERE id = 1")
        conn.commit()
        conn.close()

        with pytest.raises(ValueError, match="latest"):
            rollback_to_deployment(1, db_path=db_file)


# ═══════════════════════════════════════════════════════════════════════════
# Dashboard contribution_data function
# ═══════════════════════════════════════════════════════════════════════════

class TestDashboardContributionData:
    """Dashboard contribution_data must read from contributions sub-key only.
    We inline the logic here because Streamlit can't be imported in tests."""

    @staticmethod
    def _contribution_data(raw):
        """Inline copy of dashboard's contribution_data logic for testing."""
        import pandas as pd
        try:
            obj = json.loads(raw) if isinstance(raw, str) else raw
        except (ValueError, TypeError):
            obj = {}
        if not isinstance(obj, dict):
            return pd.DataFrame(columns=["Feature", "Contribution"])
        contribs = obj.get("contributions", {})
        if not isinstance(contribs, dict):
            return pd.DataFrame(columns=["Feature", "Contribution"])
        vals = []
        for key, value in contribs.items():
            try:
                number = float(value)
            except (ValueError, TypeError):
                continue
            vals.append((str(key), number))
        return pd.DataFrame(vals, columns=["Feature", "Contribution"]).sort_values(
            "Contribution", key=lambda col: col.abs(), ascending=False
        ) if vals else pd.DataFrame(columns=["Feature", "Contribution"])

    def test_reads_from_contributions_subkey(self):
        raw = json.dumps({
            "probability": 0.7,
            "threshold": 0.5,
            "contributions": {"files_changed": 0.05, "insertions": -0.02},
        })
        df = self._contribution_data(raw)
        assert len(df) == 2
        assert "files_changed" in df["Feature"].values
        assert "probability" not in df["Feature"].values  # must NOT read top-level keys

    def test_empty_without_contributions_key(self):
        raw = json.dumps({"probability": 0.7, "threshold": 0.5})
        df = self._contribution_data(raw)
        assert len(df) == 0


# ═══════════════════════════════════════════════════════════════════════════
# Webhook events subscription
# ═══════════════════════════════════════════════════════════════════════════

class TestWebhookSubscription:
    """Webhook auto-registration must subscribe to push + workflow_run."""

    def test_connect_subscribes_push_and_workflow_run(self, tmp_path, monkeypatch):
        db, _ = _make_db(tmp_path, add_repo=False)
        client = _client(monkeypatch, db)
        monkeypatch.setattr(webhook_module, "_verify_github_dockerfile", lambda o, r: True)
        monkeypatch.setenv("GITHUB_TOKEN", "gh-token")
        monkeypatch.setenv("PUBLIC_WEBHOOK_URL", "https://example.test/webhook/github")
        response_mock = Mock(status_code=201)
        monkeypatch.setattr(webhook_module.requests, "post", Mock(return_value=response_mock))

        resp = client.post("/repositories/connect", params={"github_url": "https://github.com/acme/app"})
        assert resp.status_code == 200
        hook_call = webhook_module.requests.post.call_args
        assert hook_call.kwargs["json"]["events"] == ["push", "workflow_run"]
