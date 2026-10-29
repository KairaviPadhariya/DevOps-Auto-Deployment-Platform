"""
Webhook Service — Phase 1, updated Week 7 (Prometheus instrumentation)
Receives GitHub push webhooks, verifies the signature, checks for a
Dockerfile, records the pipeline run, and hands off to the pipeline engine.

Week 7 additions:
  - GET /metrics endpoint exposing Prometheus text format metrics.
  - http_requests_total counter (labels: method, endpoint, status).
  - http_request_duration_seconds histogram (labels: method, endpoint).
  - GET /health endpoint for readiness/liveness probes.

Run: uvicorn app:app --reload --port 8001
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import subprocess
import time
from datetime import datetime, timezone
import sys
from urllib.parse import urlsplit
import logging
import math

import requests
from typing import Any
from fastapi import BackgroundTasks, FastAPI, Request, HTTPException, Query
from fastapi.responses import PlainTextResponse, HTMLResponse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline_engine.pipeline import run_pipeline, rollback_to_deployment

# ── Prometheus instrumentation ────────────────────────────────────────
# Import once; safe for re-import by tests because we use the default
# REGISTRY and guard against double-registration via try/except.
from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
    REGISTRY,
)

# Metric objects — create once at module level.
# Using try/except so re-imports in test suites don't crash.
REQUEST_COUNT: Any
REQUEST_DURATION: Any
try:
    REQUEST_COUNT = Counter(
        "http_requests_total",
        "Total HTTP requests processed",
        ["method", "endpoint", "status"],
    )
    REQUEST_DURATION = Histogram(
        "http_request_duration_seconds",
        "HTTP request duration in seconds",
        ["method", "endpoint"],
        buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
    )
except ValueError:
    # Already registered (e.g. during test re-imports)
    from prometheus_client import CollectorRegistry
    REQUEST_COUNT = REGISTRY._names_to_collectors.get(
        "http_requests_total",
        Counter("http_requests_total_dup", "dup", ["method", "endpoint", "status"]),
    )
    REQUEST_DURATION = REGISTRY._names_to_collectors.get(
        "http_request_duration_seconds",
        Histogram("http_request_duration_seconds_dup", "dup", ["method", "endpoint"]),
    )


# ── Application ───────────────────────────────────────────────────────
app = FastAPI(title="Webhook Service")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("webhook_service")


def _log_event(level, event, **fields):
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), "service": "webhook_service", "event": event, **fields}
    logger.log(level, json.dumps(record, sort_keys=True))

DB_PATH = os.getenv("DB_PATH", "db/platform.db")

# Route template mapping — keeps label cardinality bounded.
# Unknown paths get normalized to "/other".
_ROUTE_TEMPLATES = {
    "/webhook/github",
    "/repositories/connect",
    "/repositories",
    "/repositories/{id}/deploy",
    "/repositories/{id}/runs",
    "/deployments/{id}/metrics",
    "/rollbacks",
    "/deployments/{id}/rollback",
    "/metrics",
    "/health",
    "/predictions",
    "/predictions/dashboard",
    "/",
}


def _normalize_path(path: str) -> str:
    """Return the route template for a path, avoiding unbounded cardinality."""
    if path in _ROUTE_TEMPLATES:
        return path
    if path.startswith("/deployments/") and path.endswith("/rollback"):
        return "/deployments/{id}/rollback"
    if path.startswith("/deployments/") and path.endswith("/metrics"):
        return "/deployments/{id}/metrics"
    if path.startswith("/repositories/") and path.endswith("/runs"):
        return "/repositories/{id}/runs"
    if path.startswith("/repositories/") and path.endswith("/deploy"):
        return "/repositories/{id}/deploy"
    return "/other"


def verify_signature(
    payload_body: bytes,
    signature_header: str,
    webhook_secret: str
) -> bool:
    """Verify GitHub's HMAC-SHA256 webhook signature."""
    if not signature_header:
        return False

    expected = "sha256=" + hmac.new(
        webhook_secret.encode(),
        payload_body,
        hashlib.sha256
    ).hexdigest()

    return hmac.compare_digest(expected, signature_header)

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    columns = {row[1] for row in conn.execute("PRAGMA table_info(deployments)")}
    if columns and "access_url" not in columns:
        conn.execute("ALTER TABLE deployments ADD COLUMN access_url TEXT")
        conn.commit()
    return conn


def _parse_github_url(github_url: str) -> tuple[str, str, str]:
    """Validate and normalize a public GitHub repository URL."""
    try:
        parsed = urlsplit(github_url)
    except ValueError:
        parsed = None
    if parsed is None:
        raise HTTPException(
            status_code=400,
            detail="github_url must be https://github.com/<owner>/<repo>",
        )
    parts = parsed.path.strip("/").split("/")
    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() != "github.com"
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or len(parts) != 2
        or not all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in parts)
    ):
        raise HTTPException(
            status_code=400,
            detail="github_url must be https://github.com/<owner>/<repo>",
        )
    owner, repo = parts
    repo = repo.removesuffix(".git")
    if not repo or owner in {".", ".."} or repo in {".", ".."}:
        raise HTTPException(status_code=400, detail="GitHub repository name is missing")
    return owner, repo, f"https://github.com/{owner.lower()}/{repo.lower()}"


def _github_headers(token: str | None = None) -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _verify_github_dockerfile(owner: str, repo: str) -> bool:
    """Check the root Dockerfile using GitHub's public contents API."""
    try:
        response = requests.get(
            f"https://api.github.com/repos/{owner}/{repo}/contents/Dockerfile",
            headers=_github_headers(os.getenv("GITHUB_TOKEN")),
            timeout=10,
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Could not verify Dockerfile with GitHub: {exc}")
    if response.status_code == 404:
        return False
    if response.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"GitHub could not verify the repository contents (HTTP {response.status_code})",
        )
    try:
        return response.json().get("type") == "file"
    except (ValueError, AttributeError):
        return False


def _register_github_webhook(owner: str, repo: str, secret: str) -> tuple[bool, str | None]:
    token = os.getenv("GITHUB_TOKEN")
    callback_url = os.getenv("PUBLIC_WEBHOOK_URL")
    if not token or not callback_url:
        return False, None
    try:
        response = requests.post(
            f"https://api.github.com/repos/{owner}/{repo}/hooks",
            headers=_github_headers(token),
            json={
                "name": "web",
                "active": True,
                "events": ["push", "workflow_run"],
                "config": {
                    "url": callback_url,
                    "content_type": "json",
                    "secret": secret,
                    "insecure_ssl": "0",
                },
            },
            timeout=10,
        )
        if response.status_code in (200, 201):
            return True, None
        return False, f"GitHub webhook registration failed (HTTP {response.status_code})"
    except requests.RequestException as exc:
        return False, f"GitHub webhook registration failed: {exc}"


def _safe_run_pipeline(run_id: int) -> None:
    """Background-task wrapper shared by GitHub pushes and manual deploys."""
    try:
        run_pipeline(run_id)
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            conn = get_db()
            conn.execute(
                "UPDATE pipeline_runs SET build_status = 'failed' "
                "WHERE id = ? AND build_status = 'running'",
                (run_id,),
            )
            conn.commit()
            conn.close()
        except Exception:
            traceback.print_exc()


def _queue_pipeline(background_tasks: BackgroundTasks, run_id: int) -> None:
    background_tasks.add_task(_safe_run_pipeline, run_id)


def _resolve_latest_commit(github_url: str) -> tuple[str, str]:
    """Return the SHA and branch reported by the repository's symbolic HEAD."""
    try:
        result = subprocess.run(
            ["git", "ls-remote", "--symref", github_url, "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HTTPException(status_code=502, detail=f"Could not resolve the default branch: {exc}")
    if result.returncode != 0:
        detail = (result.stderr or "git ls-remote failed").strip()[-500:]
        raise HTTPException(status_code=502, detail=f"Could not resolve the default branch: {detail}")
    branch = "HEAD"
    sha = None
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] == "ref:" and fields[2] == "HEAD":
            branch = fields[1].removeprefix("refs/heads/")
        elif len(fields) == 2 and fields[1] == "HEAD":
            sha = fields[0]
    if not sha or not re.fullmatch(r"[0-9a-fA-F]{40,64}", sha):
        raise HTTPException(status_code=502, detail="GitHub did not return a valid default-branch commit SHA")
    return sha, branch


def _run_outcome(run: sqlite3.Row) -> dict[str, Any]:
    score = run["risk_score"]
    deployment_status = run["deployment_status"]
    build_status = run["build_status"]
    reason = None

    # Determine threshold from the stored risk_explanation, falling back to 0.7
    threshold = 0.7
    explanation = run["risk_explanation"]
    if explanation:
        try:
            expl_obj = json.loads(explanation)
            if isinstance(expl_obj, dict) and "threshold" in expl_obj:
                threshold = float(expl_obj["threshold"])
        except (ValueError, AttributeError, TypeError):
            pass

    if deployment_status == "blocked":
        deployed, blocked = False, True
        reason = "Deployment blocked by ML risk gate"
        if explanation:
            try:
                expl_obj = json.loads(explanation)
                if isinstance(expl_obj, dict) and "reason" in expl_obj:
                    reason = expl_obj["reason"]
            except (ValueError, AttributeError, TypeError):
                pass
    elif deployment_status == "live":
        deployed, blocked = True, False
        reason = "Deployment is live"
    elif deployment_status == "rolled_back":
        deployed, blocked = True, False
        reason = "Deployment was rolled back"
    elif deployment_status == "failed":
        deployed, blocked = False, True
        reason = "Deployment failed"
    elif build_status == "failed":
        deployed, blocked = False, True
        if explanation:
            try:
                expl_obj = json.loads(explanation)
                error = expl_obj.get("pipeline_error") if isinstance(expl_obj, dict) else None
                if error:
                    reason = error
            except (ValueError, AttributeError):
                pass
        reason = reason or ("Tests failed" if run["test_pass_rate"] == 0 else "Pipeline failed before deployment")
    elif build_status in ("pending", "running"):
        deployed, blocked = False, False
        reason = f"Pipeline is {build_status}"
    else:
        deployed, blocked = False, False
        reason = "No deployment recorded"

    # Use the stored threshold (not hard-coded 0.7) for verdict
    risk_level = None
    if explanation:
        try:
            expl_obj = json.loads(explanation)
            if isinstance(expl_obj, dict):
                risk_level = expl_obj.get("risk_level")
        except (ValueError, AttributeError, TypeError):
            pass

    return {
        "verdict": "likely_pass" if score is not None and score < threshold else "likely_fail",
        "deployment_status": deployment_status,
        "deployed": deployed,
        "blocked": blocked,
        "deployment_reason": reason,
        "risk_level": risk_level,
    }


# ── Middleware: instrument every request ──────────────────────────────
@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    """Records request count and duration for all endpoints except /metrics."""
    path = _normalize_path(request.url.path)
    method = request.method

    # Don't instrument the /metrics endpoint itself (avoids recursion noise)
    if path == "/metrics":
        return await call_next(request)

    start = time.time()
    status = "500"
    try:
        response = await call_next(request)
        status = str(response.status_code)
    except Exception:
        status = "500"
        raise
    finally:
        duration = time.time() - start
        REQUEST_COUNT.labels(method=method, endpoint=path, status=status).inc()
        REQUEST_DURATION.labels(method=method, endpoint=path).observe(duration)

    return response


# ── Health endpoint (for K8s probes) ──────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "healthy"}


# ── Root endpoint ─────────────────────────────────────────────────────
@app.get("/")
async def root():
    return {
        "service": "predictive-auto-deploy",
        "status": "running",
        "endpoints": [
            "/webhook/github", "/repositories/connect", "/repositories",
            "/repositories/{id}/deploy", "/repositories/{id}/runs",
            "/deployments/{id}/metrics", "/rollbacks", "/deployments/{id}/rollback",
            "/predictions", "/predictions/dashboard", "/metrics", "/health",
        ],
    }


# ── Prometheus metrics endpoint ───────────────────────────────────────
@app.get("/metrics")
async def metrics():
    """Expose Prometheus metrics in text exposition format.
    Prometheus scrapes this endpoint via the pod annotation
    prometheus.io/scrape=true, prometheus.io/port=8080."""
    return PlainTextResponse(
        content=generate_latest(REGISTRY),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.post("/webhook/github")
async def github_webhook(request: Request, background_tasks: BackgroundTasks):
    body = await request.body()
    signature = request.headers.get("X-Hub-Signature-256", "")
    try:
        payload = await request.json()
        repo_url = payload["repository"]["clone_url"]
    except (ValueError, KeyError, TypeError):
        raise HTTPException(status_code=400, detail="Invalid webhook JSON or missing repository.clone_url")
    try:
        owner, repo, normalized_url = _parse_github_url(repo_url)
    except HTTPException:
        conn = get_db()
        row = conn.execute(
            "SELECT id FROM repositories WHERE lower(github_url) = lower(?)", (repo_url,)
        ).fetchone()
        conn.close()
        if row is None:
            raise HTTPException(status_code=404, detail="Repository not registered")
        normalized_url = repo_url

    conn = get_db()
    cur = conn.cursor()

    repo_row = cur.execute(
        "SELECT id, webhook_secret FROM repositories "
        "WHERE lower(github_url) IN (lower(?), lower(?), lower(?))",
        (repo_url, normalized_url, f"{normalized_url}.git")
    ).fetchone()

    if not repo_row:
        conn.close()
        raise HTTPException(
            status_code=404,
            detail="Repository not registered"
        )

    webhook_secret = repo_row["webhook_secret"]

    if not verify_signature(body, signature, webhook_secret):
        conn.close()
        raise HTTPException(
            status_code=401,
            detail="Invalid signature"
        )

    event_type = request.headers.get("X-GitHub-Event")

    if event_type == "workflow_run":
        conn.execute("""CREATE TABLE IF NOT EXISTS workflow_predictions (
          id INTEGER PRIMARY KEY AUTOINCREMENT, repository_id INTEGER NOT NULL REFERENCES repositories(id),
          github_run_id TEXT NOT NULL, run_attempt INTEGER NOT NULL DEFAULT 1, commit_sha TEXT, workflow_name TEXT,
          prediction_status TEXT NOT NULL CHECK(prediction_status IN ('predicted','unavailable','not_predicted')),
          predicted_failure_probability REAL, predicted_failure INTEGER, risk_level TEXT,
          classification_threshold REAL, model_version TEXT, prediction_timestamp TEXT, prediction_source TEXT,
          prediction_error TEXT, actual_conclusion TEXT, actual_recorded_at TEXT,
          UNIQUE(repository_id, github_run_id, run_attempt))""")
        conn.commit()
        action = payload.get("action")
        workflow = payload.get("workflow_run") or {}
        if action not in {"requested", "in_progress", "completed"}:
            conn.close()
            return {"status": "ignored", "reason": f"workflow_run action {action} not handled"}
        github_run_id = str(workflow.get("id", ""))
        if not github_run_id:
            conn.close()
            raise HTTPException(status_code=400, detail="workflow_run.id is required")
        attempt = workflow.get("run_attempt", 1)
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            conn.close()
            raise HTTPException(status_code=400, detail="workflow_run.run_attempt must be a positive integer")
        now = datetime.now(timezone.utc).isoformat()
        if action == "completed":
            cur.execute("""INSERT INTO workflow_predictions
                (repository_id, github_run_id, run_attempt, commit_sha, workflow_name, prediction_status,
                 actual_conclusion, actual_recorded_at)
                VALUES (?, ?, ?, ?, ?, 'not_predicted', ?, ?)
                ON CONFLICT(repository_id, github_run_id, run_attempt) DO UPDATE SET
                 actual_conclusion=excluded.actual_conclusion, actual_recorded_at=excluded.actual_recorded_at""",
                (repo_row["id"], github_run_id, attempt, workflow.get("head_sha"), workflow.get("name"), workflow.get("conclusion"), now))
            conn.commit()
            conn.close()
            _log_event(logging.INFO, "workflow_actual_recorded", run_id=github_run_id, attempt=attempt, conclusion=workflow.get("conclusion"))
            return {"status": "actual_outcome_recorded"}

        existing = cur.execute("SELECT prediction_status FROM workflow_predictions WHERE repository_id=? AND github_run_id=? AND run_attempt=?",
                              (repo_row["id"], github_run_id, attempt)).fetchone()
        if existing and existing["prediction_status"] == "predicted":
            conn.close()
            return {"status": "already_predicted"}
        head_commit = workflow.get("head_commit") or {}
        event_name = workflow.get("event")
        if not isinstance(event_name, str) or not event_name.strip():
            conn.close()
            raise HTTPException(status_code=400, detail="workflow_run.event is required")
        # Read the loaded model's exact input schema instead of maintaining a second feature list here.
        # Unavailable Git diff/history values are null; no status, conclusion, duration, or build/test
        # values are passed to the predictor.
        message = head_commit.get("message")
        prediction_time = datetime.now(timezone.utc).isoformat()
        source = "requested" if action == "requested" else "in_progress_fallback"
        result, prediction_status, error = None, "unavailable", None
        try:
            schema_response = requests.get(os.getenv("ML_SERVICE_URL", "http://localhost:8002") + "/schema", timeout=5)
            schema_response.raise_for_status()
            model_schema = schema_response.json()
            features = {name: None for name in model_schema["numeric_features"]}
            features.update({name: event_name for name in model_schema["categorical_features"] if name == "event"})
            if "commit_message_length" in features:
                features["commit_message_length"] = len(message) if isinstance(message, str) else None
            response = requests.post(os.getenv("ML_SERVICE_URL", "http://localhost:8002") + "/predict-risk",
                                    json={"features": features}, timeout=5)
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict):
                raise ValueError("ML service response must be an object")
            probability = float(result["predicted_failure_probability"])
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("ML service returned an invalid failure probability")
            if not isinstance(result.get("predicted_failure"), bool):
                raise ValueError("ML service response is missing a boolean predicted_failure")
            prediction_status = "predicted"
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as exc:
            error = str(exc)[:1000]
            _log_event(logging.ERROR, "shadow_prediction_unavailable", run_id=github_run_id, error=error)
        cur.execute("""INSERT INTO workflow_predictions
            (repository_id, github_run_id, run_attempt, commit_sha, workflow_name, prediction_status,
             predicted_failure_probability, predicted_failure, risk_level, classification_threshold,
             model_version, prediction_timestamp, prediction_source, prediction_error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(repository_id, github_run_id, run_attempt) DO UPDATE SET
             prediction_status=excluded.prediction_status, predicted_failure_probability=excluded.predicted_failure_probability,
             predicted_failure=excluded.predicted_failure, risk_level=excluded.risk_level,
             classification_threshold=excluded.classification_threshold, model_version=excluded.model_version,
             prediction_timestamp=excluded.prediction_timestamp, prediction_source=excluded.prediction_source,
             prediction_error=excluded.prediction_error""",
            (repo_row["id"], github_run_id, attempt, workflow.get("head_sha"), workflow.get("name"), prediction_status,
             result.get("predicted_failure_probability") if result else None, int(result["predicted_failure"]) if result else None,
             result.get("risk_level") if result else None, result.get("classification_threshold") if result else None,
             result.get("model_version") if result else None, result.get("prediction_timestamp", prediction_time) if result else prediction_time,
             source, error))
        conn.commit()
        conn.close()
        _log_event(logging.INFO, "shadow_prediction_recorded", run_id=github_run_id, attempt=attempt, status=prediction_status, source=source)
        return {"status": prediction_status, "shadow_mode": True}

    if event_type != "push":
        conn.close()
        return {
            "status": "ignored",
            "reason": f"event type {event_type} not handled"
        }

    commit_sha = payload.get("after", "")

    # Ignore branch-deletion pushes (after is all zeros)
    if re.fullmatch(r"0{40}", commit_sha):
        conn.close()
        return {"status": "ignored", "reason": "branch deletion push"}

    # Ignore pushes to non-default branches
    ref = payload.get("ref", "")
    default_branch = None
    repo_obj = payload.get("repository") or {}
    if isinstance(repo_obj, dict):
        default_branch = repo_obj.get("default_branch")
    if default_branch and ref:
        pushed_branch = ref.removeprefix("refs/heads/")
        if pushed_branch != default_branch:
            conn.close()
            return {
                "status": "ignored",
                "reason": f"push to non-default branch '{pushed_branch}' (default: '{default_branch}')",
            }

    commit_message = payload["head_commit"]["message"] if payload.get("head_commit") else ""
    pushed_at = datetime.now(timezone.utc).isoformat()

    cur.execute(
        """INSERT INTO pipeline_runs
           (repository_id, commit_sha, commit_message, pushed_at, build_status)
           VALUES (?, ?, ?, ?, 'pending')""",
        (repo_row["id"], commit_sha, commit_message, pushed_at),
    )
    run_id = cur.lastrowid
    conn.commit()
    conn.close()

    # Fast acknowledgement keeps GitHub from timing out the push delivery.
    _queue_pipeline(background_tasks, run_id)

    return {"status": "accepted", "pipeline_run_id": run_id}


@app.get("/predictions")
async def list_predictions(limit: int = 100):
    if not 1 <= limit <= 500:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 500")
    conn = get_db()
    try:
        rows = conn.execute("""SELECT wp.*, r.name AS repository_name FROM workflow_predictions wp
             JOIN repositories r ON r.id=wp.repository_id ORDER BY COALESCE(wp.prediction_timestamp,wp.actual_recorded_at) DESC LIMIT ?""", (limit,)).fetchall()
        return {"predictions": [dict(row) for row in rows]}
    except sqlite3.OperationalError:
        return {"predictions": []}
    finally:
        conn.close()


@app.get("/predictions/dashboard", response_class=HTMLResponse)
async def prediction_dashboard():
    conn = get_db()
    try:
        rows = conn.execute("""SELECT wp.*, r.name AS repository_name FROM workflow_predictions wp
             JOIN repositories r ON r.id=wp.repository_id ORDER BY COALESCE(wp.prediction_timestamp,wp.actual_recorded_at) DESC LIMIT 200""").fetchall()
    except sqlite3.OperationalError:
        rows = []
    finally:
        conn.close()
    from html import escape
    body = "".join("<tr>" + "".join(f"<td>{escape(str(row[key] if row[key] is not None else ''))}</td>" for key in
        ("repository_name", "github_run_id", "run_attempt", "risk_level", "predicted_failure_probability", "prediction_timestamp", "model_version", "actual_conclusion", "actual_recorded_at")) + "</tr>" for row in rows)
    return "<!doctype html><html><head><title>Workflow risk predictions</title></head><body><h1>Workflow risk predictions (shadow mode)</h1><table><thead><tr><th>Repository</th><th>Run</th><th>Attempt</th><th>Risk</th><th>Failure probability</th><th>Predicted at</th><th>Model</th><th>Actual conclusion</th><th>Actual recorded at</th></tr></thead><tbody>" + body + "</tbody></table></body></html>"


@app.post("/repositories/connect")
async def connect_repository(github_url: str):
    """Registers a new repo: checks for a Dockerfile, stores it, sets up
    a webhook secret. See SRS Use Case 11.1."""
    owner, repo_name, normalized_url = _parse_github_url(github_url)

    conn = get_db()
    existing = conn.execute(
        "SELECT id, name, k8s_namespace, webhook_secret FROM repositories "
        "WHERE lower(github_url) IN (lower(?), lower(?), lower(?))",
        (normalized_url, f"{normalized_url}.git", github_url),
    ).fetchone()
    conn.close()
    if existing:
        return {
            "status": "already_connected",
            "repository_id": existing["id"],
            "repository_name": existing["name"],
            "k8s_namespace": existing["k8s_namespace"],
            "webhook_registered": False,
        }

    if not _verify_github_dockerfile(owner, repo_name):
        raise HTTPException(
            status_code=400,
            detail=f"Repository {owner}/{repo_name} has no Dockerfile at its root",
        )

    secret = secrets.token_hex(20)

    # Kubernetes namespace names must be lowercase RFC-1123 labels, so
    # sanitize the repo name and give each connected repo its own
    # isolated namespace (SRS NFR: Security — "kept separate from others").
    namespace = re.sub(r"[^a-z0-9-]", "-", repo_name.lower()).strip("-")[:63] or "repo"

    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO repositories
               (name, github_url, webhook_secret, has_dockerfile, k8s_namespace)
               VALUES (?, ?, ?, ?, ?)""",
            (repo_name, normalized_url, secret, 1, namespace),
        )
        conn.commit()
        repo_id = cur.lastrowid
    except sqlite3.IntegrityError:
        conn.close()
        # Two simultaneous requests may both verify the same URL; the unique
        # constraint still makes the second request idempotent.
        conn = get_db()
        existing = conn.execute(
            "SELECT id, name, k8s_namespace FROM repositories WHERE lower(github_url) = lower(?)",
            (normalized_url,),
        ).fetchone()
        conn.close()
        if existing:
            return {
                "status": "already_connected",
                "repository_id": existing["id"],
                "repository_name": existing["name"],
                "k8s_namespace": existing["k8s_namespace"],
                "webhook_registered": False,
            }
        raise
    else:
        conn.close()

    webhook_registered, webhook_error = _register_github_webhook(owner, repo_name, secret)

    result = {
        "status": "connected",
        "repository_id": repo_id,
        "repository_name": repo_name,
        "k8s_namespace": namespace,
        "webhook_secret": secret,
        "webhook_registered": webhook_registered,
    }
    if webhook_error:
        result["webhook_error"] = webhook_error
    return result


@app.get("/repositories")
async def list_repositories():
    conn = get_db()
    rows = conn.execute(
        """SELECT id, name, github_url, has_dockerfile, k8s_namespace, connected_at
           FROM repositories ORDER BY name COLLATE NOCASE, id"""
    ).fetchall()
    conn.close()
    return {"repositories": [dict(row) for row in rows]}


@app.post("/repositories/{repository_id}/deploy", status_code=202)
async def deploy_repository(repository_id: int, background_tasks: BackgroundTasks):
    conn = get_db()
    repository = conn.execute(
        "SELECT id, name, github_url FROM repositories WHERE id = ?", (repository_id,)
    ).fetchone()
    if not repository:
        conn.close()
        raise HTTPException(status_code=404, detail=f"Repository {repository_id} not found")

    github_url = repository["github_url"]
    conn.close()
    commit_sha, branch = _resolve_latest_commit(github_url)
    pushed_at = datetime.now(timezone.utc).isoformat()
    conn = get_db()
    cur = conn.execute(
        """INSERT INTO pipeline_runs
           (repository_id, commit_sha, commit_message, pushed_at, build_status)
           VALUES (?, ?, ?, ?, 'pending')""",
        (repository_id, commit_sha, f"Manual deploy from {branch}", pushed_at),
    )
    run_id = cur.lastrowid
    conn.commit()
    conn.close()
    _queue_pipeline(background_tasks, run_id)
    return {"status": "accepted", "pipeline_run_id": run_id, "commit_sha": commit_sha}


@app.get("/repositories/{repository_id}/runs")
async def list_repository_runs(repository_id: int):
    conn = get_db()
    exists = conn.execute("SELECT 1 FROM repositories WHERE id = ?", (repository_id,)).fetchone()
    if not exists:
        conn.close()
        raise HTTPException(status_code=404, detail=f"Repository {repository_id} not found")
    rows = conn.execute(
        """SELECT pr.id, pr.commit_sha, pr.commit_message, pr.pushed_at, pr.created_at,
                  pr.test_pass_rate, pr.risk_score, pr.risk_explanation, pr.build_status,
                  d.status AS deployment_status, d.access_url
           FROM pipeline_runs pr
           LEFT JOIN deployments d ON d.id = (
               SELECT d2.id FROM deployments d2
               WHERE d2.pipeline_run_id = pr.id ORDER BY d2.id DESC LIMIT 1
           )
           WHERE pr.repository_id = ? ORDER BY pr.created_at DESC, pr.id DESC""",
        (repository_id,),
    ).fetchall()
    conn.close()
    return {"runs": [{**dict(row), **_run_outcome(row)} for row in rows]}


@app.get("/deployments/{deployment_id}/metrics")
async def list_deployment_metrics(
    deployment_id: int,
    limit: int = Query(default=100, ge=1, le=1000),
):
    conn = get_db()
    deployment = conn.execute(
        "SELECT 1 FROM deployments WHERE id = ?", (deployment_id,)
    ).fetchone()
    if not deployment:
        conn.close()
        raise HTTPException(status_code=404, detail=f"Deployment {deployment_id} not found")
    rows = conn.execute(
        """SELECT id, deployment_id, cpu_usage, memory_usage, error_rate, latency_ms, recorded_at
           FROM metrics WHERE deployment_id = ?
           ORDER BY recorded_at DESC, id DESC LIMIT ?""",
        (deployment_id, limit),
    ).fetchall()
    conn.close()
    return {"metrics": [dict(row) for row in rows]}


@app.get("/rollbacks")
async def list_rollbacks():
    conn = get_db()
    rows = conn.execute(
        """SELECT e.id, e.deployment_id, e.trigger_type, e.triggered_by, e.reason,
                  e.rolled_back_at, d.image_tag, d.environment,
                  pr.id AS pipeline_run_id, pr.commit_sha,
                  r.id AS repository_id, r.name AS repository_name
           FROM rollback_events e
           JOIN deployments d ON d.id = e.deployment_id
           JOIN pipeline_runs pr ON pr.id = d.pipeline_run_id
           JOIN repositories r ON r.id = pr.repository_id
           ORDER BY e.rolled_back_at DESC, e.id DESC"""
    ).fetchall()
    conn.close()
    return {"rollbacks": [dict(row) for row in rows]}


@app.post("/deployments/{deployment_id}/rollback")
async def rollback_deployment_endpoint(
    deployment_id: int,
    request: Request,
    target_env: str | None = None,
    reason: str | None = None,
):
    """Roll back to an exact historical deployment ID.
    Requires authentication via X-Webhook-Secret or X-Admin-Secret header.
    ADMIN_SECRET must be set in the environment; there is no default."""
    auth_header = (
        request.headers.get("X-Webhook-Secret")
        or request.headers.get("X-Admin-Secret")
        or request.headers.get("Authorization", "").replace("Bearer ", "")
    )
    admin_secret = os.getenv("ADMIN_SECRET", "")

    conn = get_db()
    cur = conn.cursor()
    dep = cur.execute(
        """SELECT d.id, r.webhook_secret
           FROM deployments d
           JOIN pipeline_runs pr ON d.pipeline_run_id = pr.id
           JOIN repositories r ON pr.repository_id = r.id
           WHERE d.id = ?""",
        (deployment_id,),
    ).fetchone()
    conn.close()

    if not dep:
        raise HTTPException(status_code=404, detail=f"Deployment ID {deployment_id} not found")

    is_authorized = False
    if auth_header:
        if hmac.compare_digest(auth_header, dep["webhook_secret"]):
            is_authorized = True
        elif admin_secret and hmac.compare_digest(auth_header, admin_secret):
            is_authorized = True
    if not is_authorized:
        if not admin_secret:
            raise HTTPException(
                status_code=500,
                detail="ADMIN_SECRET is not configured on the server; manual rollback is disabled",
            )
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: valid X-Webhook-Secret or X-Admin-Secret header required",
        )

    try:
        result = rollback_to_deployment(
            deployment_id=deployment_id,
            target_env=target_env,
            triggered_by="manual_api",
            reason=reason or f"Manual exact rollback via API to deployment {deployment_id}",
            db_path=DB_PATH,
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

