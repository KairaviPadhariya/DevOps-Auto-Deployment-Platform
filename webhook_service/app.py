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
import os
import sqlite3
import time
from datetime import datetime, timezone
import sys
import json
import logging
import requests
import math

from typing import Any
from fastapi import BackgroundTasks, FastAPI, Request, HTTPException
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
    return conn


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
        "endpoints": ["/webhook/github", "/repositories/connect", "/predictions", "/predictions/dashboard", "/metrics", "/health"],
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

    conn = get_db()
    cur = conn.cursor()

    repo_row = cur.execute(
        "SELECT id, webhook_secret FROM repositories WHERE github_url = ?",
        (repo_url,)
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

    commit_sha = payload["after"]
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

    # Runs in the background so GitHub gets an immediate 200 response
    # (GitHub times out webhook deliveries after 10s). For real scale,
    # swap BackgroundTasks for a queue like Celery/RQ.
    def _safe_run_pipeline(rid):
        try:
            run_pipeline(rid)
        except Exception:
            import traceback
            traceback.print_exc()
            # Ensure the pipeline run is marked as failed in the DB
            # even if run_pipeline's own error handling somehow missed it
            try:
                import sqlite3 as _sqlite3
                _conn = _sqlite3.connect(os.getenv("DB_PATH", "db/platform.db"))
                _cur = _conn.cursor()
                _cur.execute(
                    "UPDATE pipeline_runs SET build_status = 'failed' "
                    "WHERE id = ? AND build_status = 'running'",
                    (rid,),
                )
                _conn.commit()
                _conn.close()
            except Exception:
                traceback.print_exc()

    background_tasks.add_task(_safe_run_pipeline, run_id)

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
    # Phase 1 stub — real version should clone/inspect the repo via GitHub API
    # to confirm a Dockerfile exists before registering.
    import re
    import secrets

    secret = secrets.token_hex(20)

    repo_name = github_url.rstrip("/").split("/")[-1]

    if repo_name.endswith(".git"):
        repo_name = repo_name[:-4]

    # Kubernetes namespace names must be lowercase RFC-1123 labels, so
    # sanitize the repo name and give each connected repo its own
    # isolated namespace (SRS NFR: Security — "kept separate from others").
    namespace = re.sub(r"[^a-z0-9-]", "-", repo_name.lower()).strip("-")[:63]

    conn = get_db()
    cur = conn.cursor()

    cur.execute(
        """INSERT INTO repositories
           (name, github_url, webhook_secret, has_dockerfile, k8s_namespace)
           VALUES (?, ?, ?, ?, ?)""",
        (repo_name, github_url, secret, 1, namespace),
    )

    conn.commit()
    repo_id = cur.lastrowid
    conn.close()

    return {
        "status": "connected",
        "repository_id": repo_id,
        "repository_name": repo_name,
        "k8s_namespace": namespace,
        "webhook_secret": secret,
    }


@app.post("/deployments/{deployment_id}/rollback")
async def rollback_deployment_endpoint(
    deployment_id: int,
    request: Request,
    target_env: str | None = None,
    reason: str | None = None,
):
    """Roll back to an exact historical deployment ID.
    Requires authentication via X-Webhook-Secret or X-Admin-Secret header."""
    auth_header = (
        request.headers.get("X-Webhook-Secret")
        or request.headers.get("X-Admin-Secret")
        or request.headers.get("Authorization", "").replace("Bearer ", "")
        or request.query_params.get("secret", "")
    )
    admin_secret = os.getenv("ADMIN_SECRET", "admin-devops-secret")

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

    is_authorized = (
        (auth_header and hmac.compare_digest(auth_header, dep["webhook_secret"]))
        or (auth_header and hmac.compare_digest(auth_header, admin_secret))
    )
    if not is_authorized:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: valid X-Webhook-Secret or X-Admin-Secret required",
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

