"""
Pipeline Engine — Phase 1-2
Clones the repo at the given commit, builds the Docker image, runs tests,
asks the ML service for a risk score, then deploys (or blocks) accordingly.

This is a starting skeleton — fill in real docker/kubectl calls once
Minikube/k3s is set up locally.
"""
import os
import shutil
import sqlite3
import subprocess
import time

import requests

DB_PATH = os.getenv("DB_PATH", "../db/platform.db")
ML_SERVICE_URL = os.getenv("ML_SERVICE_URL", "http://localhost:8002")
WORKDIR = os.getenv("PIPELINE_WORKDIR", "/tmp/pipeline_runs")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def run_pipeline(run_id: int):
    conn = get_db()
    cur = conn.cursor()
    run = cur.execute(
        """SELECT pr.*, r.github_url, r.name as repo_name
           FROM pipeline_runs pr JOIN repositories r ON pr.repository_id = r.id
           WHERE pr.id = ?""",
        (run_id,),
    ).fetchone()

    if run is None:
        conn.close()
        raise ValueError(f"No pipeline run with id {run_id}")

    _update_status(cur, run_id, "running")
    conn.commit()

    repo_dir = os.path.join(WORKDIR, f"run_{run_id}")
    shutil.rmtree(repo_dir, ignore_errors=True)
    os.makedirs(repo_dir, exist_ok=True)

    try:
        # 1. Clone at the specific commit
        _sh(f"git clone {run['github_url']} {repo_dir}")
        _sh(f"git checkout {run['commit_sha']}", cwd=repo_dir)

        # 2. Confirm Dockerfile still present, build the image
        if not os.path.exists(os.path.join(repo_dir, "Dockerfile")):
            _update_status(cur, run_id, "failed")
            conn.commit()
            return

        image_tag = f"{run['repo_name']}:{run['commit_sha'][:8]}"
        build_start = time.time()
        _sh(f"docker build -t {image_tag} .", cwd=repo_dir)
        build_time = time.time() - build_start

        # 3. Run tests (adjust command per project convention, e.g. pytest,
        # npm test — could also be read from a config file in the repo)
        test_result = subprocess.run(
            ["docker", "run", "--rm", image_tag, "sh", "-c", "pytest || npm test"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
        )
        tests_passed = test_result.returncode == 0

        cur.execute(
            """UPDATE pipeline_runs
               SET build_status = ?, build_time_sec = ?, test_pass_rate = ?
               WHERE id = ?""",
            ("passed" if tests_passed else "failed", build_time,
             1.0 if tests_passed else 0.0, run_id),
        )
        conn.commit()

        if not tests_passed:
            return

        # 4. Ask the ML service for a risk score before deploying
        risk = _get_risk_score(run, build_time)
        cur.execute(
            "UPDATE pipeline_runs SET risk_score = ?, risk_explanation = ? WHERE id = ?",
            (risk["risk_score"], str(risk.get("explanation", {})), run_id),
        )
        conn.commit()

        # 5. Deploy if risk is acceptable (threshold is a starting point —
        # tune this once you have real data)
        RISK_THRESHOLD = 0.7
        if risk["risk_score"] < RISK_THRESHOLD:
            _deploy(cur, conn, run_id, image_tag)
        else:
            print(f"Run {run_id}: risk score {risk['risk_score']} too high, blocking deploy")

    finally:
        conn.close()


def _get_risk_score(run, build_time_sec):
    """Calls the ML service. Falls back to medium risk (0.5) if the
    service is unreachable — required by SRS NFR: Reliability."""
    features = {
        "lines_added": run["lines_added"] or 0,
        "lines_deleted": run["lines_deleted"] or 0,
        "files_changed": run["files_changed"] or 0,
        "build_time_sec": build_time_sec,
        "test_pass_rate": run["test_pass_rate"] or 1.0,
        "commit_message_length": len(run["commit_message"] or ""),
    }
    try:
        resp = requests.post(f"{ML_SERVICE_URL}/predict-risk", json=features, timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        print(f"ML service unreachable ({e}), falling back to medium risk")
        return {"risk_score": 0.5, "explanation": {"fallback": "ml_service_unreachable"}}


def _deploy(cur, conn, run_id, image_tag):
    """Deploys the image into the repo's own K8s namespace.
    Placeholder — wire this up once Minikube/k3s is running (Phase 2)."""
    cur.execute(
        "INSERT INTO deployments (pipeline_run_id, status, image_tag) VALUES (?, 'deploying', ?)",
        (run_id, image_tag),
    )
    deployment_id = cur.lastrowid
    conn.commit()

    # Example kubectl-based deploy (uncomment/adapt once cluster is ready):
    # _sh(f"kubectl set image deployment/app app={image_tag} -n {namespace}")

    cur.execute("UPDATE deployments SET status = 'live' WHERE id = ?", (deployment_id,))
    conn.commit()
    return deployment_id


def _update_status(cur, run_id, status):
    cur.execute("UPDATE pipeline_runs SET build_status = ? WHERE id = ?", (status, run_id))


def _sh(cmd, cwd=None):
    result = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}\n{result.stderr}")
    return result.stdout
