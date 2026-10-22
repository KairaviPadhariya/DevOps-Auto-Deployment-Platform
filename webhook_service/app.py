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

from typing import Any
from fastapi import BackgroundTasks, FastAPI, Request, HTTPException
from fastapi.responses import PlainTextResponse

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

DB_PATH = os.getenv("DB_PATH", "db/platform.db")

# Route template mapping — keeps label cardinality bounded.
# Unknown paths get normalized to "/other".
_ROUTE_TEMPLATES = {
    "/webhook/github",
    "/repositories/connect",
    "/deployments/{id}/rollback",
    "/metrics",
    "/health",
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
        "endpoints": ["/webhook/github", "/repositories/connect", "/metrics", "/health"],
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

    payload = await request.json()

    repo_url = payload["repository"]["clone_url"]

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

