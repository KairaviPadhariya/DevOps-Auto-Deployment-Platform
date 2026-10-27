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

import requests
from typing import Any
from fastapi import BackgroundTasks, FastAPI, Request, HTTPException, Query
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
    "/repositories",
    "/repositories/{id}/deploy",
    "/repositories/{id}/runs",
    "/deployments/{id}/metrics",
    "/rollbacks",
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
                "events": ["push"],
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
    if deployment_status == "live":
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
        explanation = run["risk_explanation"]
        if explanation:
            try:
                error = json.loads(explanation).get("pipeline_error")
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
    return {
        "verdict": "likely_pass" if score is not None and score < 0.7 else "likely_fail",
        "deployment_status": deployment_status,
        "deployed": deployed,
        "blocked": blocked,
        "deployment_reason": reason,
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
            "/deployments/{id}/metrics", "/rollbacks", "/metrics", "/health",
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

    payload = await request.json()

    repo_url = payload["repository"]["clone_url"]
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

    # Fast acknowledgement keeps GitHub from timing out the push delivery.
    _queue_pipeline(background_tasks, run_id)

    return {"status": "accepted", "pipeline_run_id": run_id}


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

