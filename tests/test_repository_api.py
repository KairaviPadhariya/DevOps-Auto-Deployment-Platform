"""Repository, run, metric, and rollback API coverage."""
import sqlite3
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import webhook_service.app as webhook
from pipeline_engine import k8s_deploy
from pipeline_engine.pipeline import _detect_container_port


@pytest.fixture
def client(tmp_path, monkeypatch):
    db_path = tmp_path / "platform.db"
    conn = sqlite3.connect(db_path)
    schema = Path(__file__).resolve().parents[1] / "db" / "schema.sql"
    conn.executescript(schema.read_text())
    conn.close()
    monkeypatch.setattr(webhook, "DB_PATH", str(db_path))
    with TestClient(webhook.app) as test_client:
        yield test_client, db_path


def add_repository(db_path, github_url="https://github.com/acme/widget"):
    conn = sqlite3.connect(db_path)
    cur = conn.execute(
        "INSERT INTO repositories (name, github_url, webhook_secret) VALUES (?, ?, ?)",
        ("widget", github_url, "test-secret"),
    )
    repository_id = cur.lastrowid
    conn.commit()
    conn.close()
    return repository_id


def test_connect_requires_github_repository_url(client):
    test_client, _ = client
    response = test_client.post(
        "/repositories/connect", params={"github_url": "http://github.com/acme/widget"}
    )
    assert response.status_code == 400
    assert "https://github.com/<owner>/<repo>" in response.json()["detail"]


def test_connect_rejects_repo_without_root_dockerfile(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setattr(webhook, "_verify_github_dockerfile", lambda owner, repo: False)
    response = test_client.post(
        "/repositories/connect", params={"github_url": "https://github.com/acme/no-image"}
    )
    assert response.status_code == 400
    assert "has no Dockerfile at its root" in response.json()["detail"]


def test_connect_registers_repo_and_push_hook(client, monkeypatch):
    test_client, db_path = client
    monkeypatch.setattr(webhook, "_verify_github_dockerfile", lambda owner, repo: True)
    monkeypatch.setenv("GITHUB_TOKEN", "gh-test-token")
    monkeypatch.setenv("PUBLIC_WEBHOOK_URL", "https://example.test/webhook/github")
    response_mock = Mock(status_code=201)
    monkeypatch.setattr(webhook.requests, "post", Mock(return_value=response_mock))

    response = test_client.post(
        "/repositories/connect", params={"github_url": "https://github.com/acme/widget.git"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["webhook_registered"] is True
    assert data["repository_name"] == "widget"
    hook_call = webhook.requests.post.call_args
    assert hook_call.args[0] == "https://api.github.com/repos/acme/widget/hooks"
    assert hook_call.kwargs["json"]["events"] == ["push", "workflow_run"]
    assert hook_call.kwargs["json"]["config"]["secret"] == data["webhook_secret"]

    conn = sqlite3.connect(db_path)
    assert conn.execute(
        "SELECT has_dockerfile FROM repositories WHERE id = ?", (data["repository_id"],)
    ).fetchone()[0] == 1
    conn.close()


def test_connect_is_idempotent(client, monkeypatch):
    test_client, db_path = client
    repository_id = add_repository(db_path)
    verifier = Mock(side_effect=AssertionError("existing repo should not be rechecked"))
    monkeypatch.setattr(webhook, "_verify_github_dockerfile", verifier)

    response = test_client.post(
        "/repositories/connect", params={"github_url": "https://github.com/acme/widget.git"}
    )
    assert response.status_code == 200
    assert response.json()["status"] == "already_connected"
    assert response.json()["repository_id"] == repository_id
    assert response.json()["webhook_registered"] is False


def test_manual_deploy_creates_run_and_queues_pipeline(client, monkeypatch):
    test_client, db_path = client
    repository_id = add_repository(db_path)
    sha = "a" * 40
    monkeypatch.setattr(webhook, "_resolve_latest_commit", lambda url: (sha, "main"))
    run = Mock()
    monkeypatch.setattr(webhook, "run_pipeline", run)

    response = test_client.post(f"/repositories/{repository_id}/deploy")
    assert response.status_code == 202
    assert response.json()["commit_sha"] == sha
    run_id = response.json()["pipeline_run_id"]
    run.assert_called_once_with(run_id)

    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT repository_id, commit_sha, build_status FROM pipeline_runs WHERE id = ?",
        (run_id,),
    ).fetchone()
    conn.close()
    assert row == (repository_id, sha, "pending")


def test_repository_runs_include_verdict_and_deployment_outcome(client):
    test_client, db_path = client
    repository_id = add_repository(db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.execute(
        """INSERT INTO pipeline_runs
           (repository_id, commit_sha, build_status, risk_score, risk_explanation)
           VALUES (?, ?, 'passed', 0.78, '{}')""",
        (repository_id, "b" * 40),
    )
    run_id = cur.lastrowid
    conn.execute(
        "INSERT INTO deployments (pipeline_run_id, status, image_tag, access_url) "
        "VALUES (?, 'live', 'widget:abc12345', 'http://192.168.49.2:30080')",
        (run_id,),
    )
    conn.commit()
    conn.close()

    response = test_client.get(f"/repositories/{repository_id}/runs")
    assert response.status_code == 200
    run = response.json()["runs"][0]
    assert run["risk_score"] == 0.78
    assert run["risk_explanation"] == "{}"
    assert run["build_status"] == "passed"
    assert run["deployment_status"] == "live"
    assert run["verdict"] == "likely_fail"
    assert run["deployed"] is True
    assert run["blocked"] is False
    assert run["deployment_reason"] == "Deployment is live"
    assert run["access_url"] == "http://192.168.49.2:30080"


def test_metrics_endpoint_returns_latest_n_rows(client):
    test_client, db_path = client
    repository_id = add_repository(db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.execute(
        "INSERT INTO pipeline_runs (repository_id, commit_sha) VALUES (?, ?)",
        (repository_id, "c" * 40),
    )
    dep = conn.execute(
        "INSERT INTO deployments (pipeline_run_id, status) VALUES (?, 'live')", (cur.lastrowid,)
    )
    for cpu in (0.1, 0.2, 0.3):
        conn.execute("INSERT INTO metrics (deployment_id, cpu_usage) VALUES (?, ?)", (dep.lastrowid, cpu))
    conn.commit()
    deployment_id = dep.lastrowid
    conn.close()

    response = test_client.get(f"/deployments/{deployment_id}/metrics?limit=2")
    assert response.status_code == 200
    assert [row["cpu_usage"] for row in response.json()["metrics"]] == [0.3, 0.2]


def test_rollbacks_and_repository_list(client):
    test_client, db_path = client
    repository_id = add_repository(db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.execute(
        "INSERT INTO pipeline_runs (repository_id, commit_sha) VALUES (?, ?)",
        (repository_id, "d" * 40),
    )
    dep = conn.execute(
        "INSERT INTO deployments (pipeline_run_id, status) VALUES (?, 'rolled_back')",
        (cur.lastrowid,),
    )
    conn.execute(
        "INSERT INTO rollback_events (deployment_id, trigger_type, reason) VALUES (?, ?, ?)",
        (dep.lastrowid, "manual_api", "smoke test"),
    )
    conn.commit()
    conn.close()

    repos = test_client.get("/repositories").json()["repositories"]
    assert repos[0]["id"] == repository_id
    assert "webhook_secret" not in repos[0]
    rollbacks = test_client.get("/rollbacks").json()["rollbacks"]
    assert rollbacks[0]["repository_id"] == repository_id
    assert rollbacks[0]["reason"] == "smoke test"


def test_dockerfile_port_is_used_in_manifests(tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM python:3.12\nEXPOSE 5000/tcp 5001/udp\n")
    assert _detect_container_port(str(dockerfile)) == 5000
    rendered = k8s_deploy._render_manifest("widget", "widget:tag", "acme", 5000)
    assert 'prometheus.io/port: "5000"' in rendered
    assert "containerPort: 5000" in rendered
    assert "targetPort: 5000" in rendered
    assert "{{CONTAINER_PORT}}" not in rendered
