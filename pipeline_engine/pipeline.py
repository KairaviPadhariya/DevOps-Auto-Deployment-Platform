"""
Pipeline Engine — Phase 1-2
Clones the repo at the given commit, builds the Docker image, runs tests,
asks the ML service for a risk score, then deploys (or blocks) accordingly.

This is a starting skeleton — fill in real docker/kubectl calls once
Minikube/k3s is set up locally.
"""
from anyio import run
import os
import shutil
import sqlite3
import subprocess
import time

import requests

from pipeline_engine import k8s_deploy

DB_PATH = os.getenv("DB_PATH", "db/platform.db")
ML_SERVICE_URL = os.getenv("ML_SERVICE_URL", "http://localhost:8002")
WORKDIR = os.getenv("PIPELINE_WORKDIR", "/tmp/pipeline_runs")

# DEMO_MODE=true skips real git clone / docker build / kubectl deploy and
# simulates realistic numbers instead. Use this for the project review
# before Minikube/Docker build integration (Phase 2) is finished — the
# webhook receipt, DB writes, and ML risk call are all still 100% real.
DEMO_MODE = os.getenv("DEMO_MODE", "true").lower() == "true"


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def run_pipeline(run_id: int):
    conn = get_db()
    cur = conn.cursor()
    run = cur.execute(
        """SELECT pr.*, r.github_url, r.name as repo_name, r.k8s_namespace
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

    try:
        if DEMO_MODE:
            image_tag, build_time, tests_passed = _simulate_build_and_test(
                cur, run, run_id
            )
        else:
            shutil.rmtree(repo_dir, ignore_errors=True)
            os.makedirs(repo_dir, exist_ok=True)

            # 1. Clone at the specific commit
            _sh(f"git clone {run['github_url']} {repo_dir}")
            _sh(f"git checkout {run['commit_sha']}", cwd=repo_dir)

            # 2. Confirm Dockerfile still present, build the image
            if not os.path.exists(os.path.join(repo_dir, "Dockerfile")):
                _update_status(cur, run_id, "failed")
                conn.commit()
                return

            image_tag = f"{run['repo_name'].lower()}:{run['commit_sha'][:8]}"            
            build_start = time.time()
            _sh(f"docker build -t {image_tag} .", cwd=repo_dir)
            build_time = time.time() - build_start

            # 3. Run tests (adjust command per project convention, e.g.
            # pytest, npm test — could also be read from a repo config file)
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

        # Re-read the row so we pick up lines_added/etc written just now
        # (matters in DEMO_MODE, where those are set after `run` was loaded)
        run = _refetch_run(cur, run_id)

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
        raw_score = risk["risk_score"]
        score = raw_score if isinstance(raw_score, (int, float)) else 0.5
        if float(score) < RISK_THRESHOLD:
            _deploy(cur, conn, run_id, image_tag, run["repo_name"], run["k8s_namespace"])
        else:
            print(f"Run {run_id}: risk score {risk['risk_score']} too high, blocking deploy")

    finally:
        conn.close()


def _simulate_build_and_test(cur, run, run_id):
    """DEMO_MODE stand-in for the real clone/build/test steps. Produces
    realistic-looking numbers so the ML risk call and deploy step still
    run for real. Swap DEMO_MODE off once Docker/K8s integration is done."""
    import random

    time.sleep(1.5)  # feels like a real build in a live demo
    build_time = round(random.uniform(15, 90), 1)
    tests_passed = random.random() > 0.15  # ~85% pass rate, like real CI

    # ~60% small/typical commits (should come out low-risk), ~40% large
    # commits (should come out high-risk) — gives a demo with a mix of
    # auto-deploys and risk-blocked deploys instead of all-one-outcome.
    if random.random() < 0.6:
        lines_added = random.randint(3, 40)
        lines_deleted = random.randint(0, 15)
        files_changed = random.randint(1, 3)
    else:
        lines_added = random.randint(120, 350)
        lines_deleted = random.randint(50, 180)
        files_changed = random.randint(6, 14)

    cur.execute(
        """UPDATE pipeline_runs
           SET build_status = ?, build_time_sec = ?, test_pass_rate = ?,
               lines_added = ?, lines_deleted = ?, files_changed = ?
           WHERE id = ?""",
        ("passed" if tests_passed else "failed", build_time,
         1.0 if tests_passed else round(random.uniform(0.3, 0.9), 2),
         lines_added, lines_deleted, files_changed, run_id),
    )

    image_tag = f"{run['repo_name'].lower()}:{run['commit_sha'][:8]}-demo"
    return image_tag, build_time, tests_passed


def _refetch_run(cur, run_id):
    return cur.execute(
        """SELECT pr.*, r.github_url, r.name as repo_name, r.k8s_namespace
           FROM pipeline_runs pr JOIN repositories r ON pr.repository_id = r.id
           WHERE pr.id = ?""",
        (run_id,),
    ).fetchone()


def _get_risk_score(run, build_time_sec) -> dict[str, float | dict]:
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


def _deploy(cur, conn, run_id, image_tag, app_name, namespace):
    """Deploys the image into the repo's own K8s namespace (Phase 2,
    Week 5). In DEMO_MODE this just records the deployment as live so a
    live demo doesn't depend on a running cluster. Outside DEMO_MODE it
    applies real manifests via kubectl and only marks the deployment
    'live' once the rollout is actually healthy."""
    cur.execute(
        "INSERT INTO deployments (pipeline_run_id, status, image_tag) VALUES (?, 'deploying', ?)",
        (run_id, image_tag),
    )
    deployment_id = cur.lastrowid
    conn.commit()

    if DEMO_MODE:
        time.sleep(0.5)
        cur.execute("UPDATE deployments SET status = 'live' WHERE id = ?", (deployment_id,))
    else:
        try:
            k8s_deploy.apply_deployment(namespace, app_name, image_tag)
            healthy = k8s_deploy.check_rollout_health(namespace, app_name)
            new_status = "live" if healthy else "failed"
        except RuntimeError as e:
            print(f"Deployment {deployment_id} failed: {e}")
            new_status = "failed"
        cur.execute(
            "UPDATE deployments SET status = ? WHERE id = ?", (new_status, deployment_id)
        )

    conn.commit()
    return deployment_id


def _update_status(cur, run_id, status):
    cur.execute("UPDATE pipeline_runs SET build_status = ? WHERE id = ?", (status, run_id))


def _sh(cmd, cwd=None):
    result = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}\n{result.stderr}")
    return result.stdout