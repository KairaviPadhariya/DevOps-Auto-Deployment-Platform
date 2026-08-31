"""
Webhook Service — Phase 1
Receives GitHub push webhooks, verifies the signature, checks for a
Dockerfile, records the pipeline run, and hands off to the pipeline engine.

Run: uvicorn app:app --reload --port 8001
"""
import hashlib
import hmac
import os
import sqlite3
from datetime import datetime
import sys

from fastapi import BackgroundTasks, FastAPI, Request, HTTPException

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline_engine.pipeline import run_pipeline

app = FastAPI(title="Webhook Service")

DB_PATH = os.getenv("DB_PATH", "db/platform.db")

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
    pushed_at = datetime.utcnow().isoformat()

    if repo_row is None:
        conn.close()
        raise HTTPException(status_code=404, detail="Repository not connected")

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
