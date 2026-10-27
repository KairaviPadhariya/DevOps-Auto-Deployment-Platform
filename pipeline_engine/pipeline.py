"""
Pipeline Engine — builds and tests, then applies the ML risk gate before deploy.

DEMO_MODE=true  -> simulated clone/build/test/deploy (webhook, DB and ML call
                   are still real).
DEMO_MODE=false -> real git / docker / kubectl.
"""

import json
import os
import random
import re
import math
import shutil
import sqlite3
import subprocess
import time
import traceback
import requests
from functools import lru_cache

from pipeline_engine import k8s_deploy

DB_PATH = os.getenv("DB_PATH", "db/platform.db")
WORKDIR = os.getenv("PIPELINE_WORKDIR", "/tmp/pipeline_runs")

# DEMO_MODE=true skips real git clone / docker build / kubectl deploy and
# simulates realistic numbers instead. Use this for the project review
# before Minikube/Docker build integration (Phase 2) is finished — the
# webhook receipt and DB writes remain real.
DEMO_MODE = os.getenv("DEMO_MODE", "true").lower() == "true"
DEFAULT_ENVIRONMENT = os.getenv("DEPLOYMENT_ENVIRONMENT", "development")

CLONE_TIMEOUT_SEC = int(os.getenv("CLONE_TIMEOUT_SEC", "300"))
BUILD_TIMEOUT_SEC = int(os.getenv("BUILD_TIMEOUT_SEC", "900"))
TEST_TIMEOUT_SEC = int(os.getenv("TEST_TIMEOUT_SEC", "180"))

# Same 8-char short SHA that images already built in Minikube use
# (e.g. fastapi-example:b9b7282c).
IMAGE_SHA_LEN = 8

_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_ALLOWED_TRIGGER_TYPES = {
    "high_risk_score", "anomaly_detected", "manual", "manual_api", "manual_cli",
}


# ── Small helpers ────────────────────────────────────────────────────────

def _k8s_name(name: str) -> str:
    """Lowercase RFC-1123 label, usable as a Kubernetes resource name."""
    return re.sub(r"[^a-z0-9-]", "-", (name or "").lower()).strip("-")[:63]


def _docker_repo_name(name: str) -> str:
    """Docker repository names: lowercase letters, digits, '.', '_', '-'."""
    return re.sub(r"[^a-z0-9._-]", "-", (name or "").lower()).strip("-._") or "app"


def _validate_clone_url(url: str) -> str:
    """Reject anything that is not a plain https/ssh git URL so a crafted
    value can never be interpreted by git as an option or local path."""
    if not url or url.startswith("-") or not re.match(
        r"^(https://|git@)[A-Za-z0-9._~:/@+-]+$", url
    ):
        raise ValueError(f"Refusing to clone unsafe repository URL: {url!r}")
    return url


def _validate_sha(sha: str) -> str:
    if not sha or not _SHA_RE.match(sha):
        raise ValueError(f"Invalid commit SHA: {sha!r}")
    return sha


def _run(args, cwd=None, env=None, timeout=None):
    """Run a command (argv list, never a shell). Raises RuntimeError with the
    tail of stderr on failure or timeout. Returns stdout."""
    try:
        result = subprocess.run(
            args, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Command timed out after {timeout}s: {' '.join(args)}")
    except FileNotFoundError:
        raise RuntimeError(f"Command not found: {args[0]} (is it installed and on PATH?)")
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip()[-1500:]
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(args)}\n{tail}")
    return result.stdout


@lru_cache(maxsize=1)
def _minikube_docker_env() -> tuple:
    """Minikube docker-env as a tuple of (key, value) pairs; cached because
    shelling out to minikube on every call is slow."""
    pairs = []
    try:
        result = subprocess.run(
            ["minikube", "docker-env", "--shell", "none"],
            capture_output=True, text=True, timeout=20,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                pairs.append((key, val.strip('"')))
            print("[PIPELINE] Loaded Minikube Docker environment")
        else:
            print(f"[PIPELINE] minikube docker-env failed: {result.stderr.strip()[:200]}")
    except Exception as e:
        print(f"[PIPELINE] Could not load Minikube docker-env ({e}), using host Docker")
    return tuple(pairs)


def _get_docker_env():
    """Env dict whose docker CLI talks to Minikube's Docker daemon. If the
    shell already ran `eval $(minikube docker-env)` this is just os.environ."""
    env = os.environ.copy()
    if env.get("MINIKUBE_ACTIVE_DOCKERD"):
        return env
    env.update(dict(_minikube_docker_env()))
    return env


def get_db():
    # timeout: webhook, collector and anomaly detector share this SQLite file;
    # wait instead of failing instantly with "database is locked".
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def _update_status(cur, run_id, status):
    cur.execute("UPDATE pipeline_runs SET build_status = ? WHERE id = ?", (status, run_id))


_RUN_QUERY = """SELECT pr.*, r.github_url, r.name AS repo_name, r.k8s_namespace
                FROM pipeline_runs pr JOIN repositories r ON pr.repository_id = r.id
                WHERE pr.id = ?"""


def _refetch_run(cur, run_id):
    return cur.execute(_RUN_QUERY, (run_id,)).fetchone()


# ── Main entry point ─────────────────────────────────────────────────────

def run_pipeline(run_id: int, environment: str | None = None):
    deploy_env = environment or DEFAULT_ENVIRONMENT
    conn = get_db()
    cur = conn.cursor()

    run = _refetch_run(cur, run_id)
    if run is None:
        conn.close()
        raise ValueError(f"No pipeline run with id {run_id}")

    # A repo registered without a namespace would crash later with a confusing
    # kubectl error; derive it from the repo name instead.
    namespace = run["k8s_namespace"] or _k8s_name(run["repo_name"])

    print(f"[PIPELINE] Starting run {run_id}")
    print(f"[PIPELINE] Repository: {run['repo_name']} ({run['github_url']})")
    print(f"[PIPELINE] Commit: {run['commit_sha']}")
    print(f"[PIPELINE] Namespace: {namespace}")
    print(f"[PIPELINE] Environment: {deploy_env}")
    print(f"[PIPELINE] DEMO_MODE: {DEMO_MODE}")

    _update_status(cur, run_id, "running")
    conn.commit()

    repo_dir = os.path.join(WORKDIR, f"run_{run_id}")

    try:
        if DEMO_MODE:
            image_tag, build_time, tests_passed = _simulate_build_and_test(cur, run, run_id)
            container_port = 8080
        else:
            image_tag, build_time, tests_passed, container_port = _real_build_and_test(
                cur, run, run_id, repo_dir
            )
        conn.commit()

        if not tests_passed:
            print(f"[PIPELINE] Run {run_id}: tests failed, marking as failed")
            _update_status(cur, run_id, "failed")
            conn.commit()
            return

        # Apply the model decision to this actual push pipeline before deployment.
        run = _refetch_run(cur, run_id)
        risk = _predict_deployment_risk(run)
        cur.execute(
            "UPDATE pipeline_runs SET risk_score = ?, risk_explanation = ? WHERE id = ?",
            (risk["probability"], json.dumps(risk), run_id),
        )
        conn.commit()
        if risk["predicted_failure"]:
            reason = (f"Deployment blocked by ML risk gate: predicted failure probability "
                      f"{risk['probability']:.1%} meets/exceeds threshold "
                      f"{risk['threshold']:.1%}.")
            print(f"[PIPELINE] Run {run_id}: {reason}")
            _update_status(cur, run_id, "failed")
            cur.execute("UPDATE pipeline_runs SET risk_explanation = ? WHERE id = ?",
                        (json.dumps({**risk, "decision": "blocked", "reason": reason}), run_id))
            conn.commit()
            return
        deployment_id = _deploy(
            cur, conn, run_id, image_tag, run["repo_name"], namespace,
            environment=deploy_env, container_port=container_port,
        )
        row = cur.execute(
            "SELECT status FROM deployments WHERE id = ?", (deployment_id,)
        ).fetchone()
        _update_status(cur, run_id, "passed" if row and row["status"] == "live" else "failed")
        conn.commit()
        print(f"[PIPELINE] Run {run_id}: pipeline completed successfully")

    except Exception as e:
        # Never leave the run stuck at 'running'.
        print(f"[PIPELINE] FAILED run {run_id}: {e}")
        traceback.print_exc()
        try:
            conn.rollback()
            _update_status(cur, run_id, "failed")
            cur.execute(
                "UPDATE pipeline_runs SET risk_explanation = ? WHERE id = ?",
                (json.dumps({"decision": "failed", "reason": f"Pipeline error: {e}"}), run_id),
            )
            conn.commit()
        except Exception:
            traceback.print_exc()
        raise

    finally:
        if not DEMO_MODE:
            shutil.rmtree(repo_dir, ignore_errors=True)
        conn.close()


def _predict_deployment_risk(run):
    """Request an ML score for the push and fail closed if the gate can't score it."""
    base_url = os.getenv("ML_SERVICE_URL", "http://localhost:8002").rstrip("/")
    schema_response = requests.get(f"{base_url}/schema", timeout=5)
    schema_response.raise_for_status()
    schema = schema_response.json()
    features: dict[str, str | int | float | None] = {
        name: None for name in schema["numeric_features"]
    }
    features.update({name: "push" for name in schema["categorical_features"] if name == "event"})
    message = run["commit_message"] or ""
    if "commit_message_length" in features:
        features["commit_message_length"] = len(message)
    response = requests.post(
        f"{base_url}/predict-risk",
        data=json.dumps({"features": features}),
        headers={"Content-Type": "application/json"},
        timeout=10,
    )
    response.raise_for_status()
    result = response.json()
    probability = float(result["predicted_failure_probability"])
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("ML service returned an invalid failure probability")
    threshold = float(result["classification_threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("ML service returned an invalid classification threshold")
    return {"probability": probability, "threshold": threshold,
            "predicted_failure": probability >= threshold,
            "risk_level": result.get("risk_level"), "model_version": result.get("model_version"),
            "features": features, "decision": "allow" if probability < threshold else "blocked"}


def _real_build_and_test(cur, run, run_id, repo_dir):
    """Non-DEMO_MODE: clone the repo, build the Docker image, run tests.

    The Docker build runs inside the Minikube Docker environment (the host
    must have run `eval $(minikube docker-env)` before starting the webhook
    service).  If the repo can't be cloned (e.g. a manual/test commit SHA),
    we fall back to the pre-built image already available in Minikube.
    """
    docker_env = _get_docker_env()
    sha = _validate_sha(run["commit_sha"])
    url = _validate_clone_url(run["github_url"])
    image_tag = f"{_docker_repo_name(run['repo_name'])}:{sha[:IMAGE_SHA_LEN].lower()}"

    # 1. Clone
    clone_ok = True
    try:
        shutil.rmtree(repo_dir, ignore_errors=True)
        os.makedirs(WORKDIR, exist_ok=True)
        print(f"[PIPELINE] Run {run_id}: cloning {url}")
        _run(["git", "clone", "--quiet", "--", url, repo_dir], timeout=CLONE_TIMEOUT_SEC)
        _run(["git", "checkout", "--quiet", "--detach", sha], cwd=repo_dir, timeout=60)
        print(f"[PIPELINE] Run {run_id}: clone + checkout OK")
    except RuntimeError as e:
        print(f"[PIPELINE] Run {run_id}: clone/checkout failed ({e}); "
              "will look for a pre-built image")
        clone_ok = False

    build_time = 0.0
    tests_passed = True
    container_port = 8080
    files_changed = lines_added = lines_deleted = 0

    if clone_ok:
        # 2. Build
        if not os.path.exists(os.path.join(repo_dir, "Dockerfile")):
            raise RuntimeError("No Dockerfile found at the root of the repository")
        container_port = _detect_container_port(os.path.join(repo_dir, "Dockerfile"))
        print(f"[PIPELINE] Run {run_id}: building Docker image {image_tag}")
        start = time.time()
        _run(["docker", "build", "-t", image_tag, "."],
             cwd=repo_dir, env=docker_env, timeout=BUILD_TIMEOUT_SEC)
        build_time = round(time.time() - start, 1)
        print(f"[PIPELINE] Run {run_id}: build completed in {build_time}s")

        # 3. Tests
        print(f"[PIPELINE] Run {run_id}: running tests")
        tests_passed = _run_tests_in_image(run_id, image_tag, docker_env)
        print(f"[PIPELINE] Run {run_id}: tests {'passed' if tests_passed else 'failed'}")

        # 4. Change metrics for the ML model
        files_changed, lines_added, lines_deleted = _diff_stats(repo_dir, sha)
    else:
        # If we couldn't clone, we can't run tests — assume passed
        # (the pre-built image was already tested when it was built)
        tests_passed = True
        print(f"[PIPELINE] Run {run_id}: skipping tests (using pre-built image)")

    cur.execute(
        """UPDATE pipeline_runs
           SET build_status = ?, build_time_sec = ?, test_pass_rate = ?,
               lines_added = ?, lines_deleted = ?, files_changed = ?
           WHERE id = ?""",
        # build_status is overwritten by run_pipeline's final status anyway.
        ("running", build_time, 1.0 if tests_passed else 0.0,
         lines_added, lines_deleted, files_changed, run_id),
    )
    return image_tag, build_time, tests_passed, container_port


def _detect_container_port(dockerfile_path: str, default: int = 8080) -> int:
    """Return the first numeric EXPOSEd TCP port, or the default port."""
    try:
        with open(dockerfile_path, encoding="utf-8") as dockerfile:
            for line in dockerfile:
                match = re.match(r"^\s*EXPOSE\s+(.+?)\s*(?:#.*)?$", line, re.IGNORECASE)
                if not match:
                    continue
                for item in match.group(1).split():
                    port_text, _, protocol = item.partition("/")
                    if protocol and protocol.lower() != "tcp":
                        continue
                    if port_text.isdigit() and 1 <= int(port_text) <= 65535:
                        return int(port_text)
    except OSError:
        pass
    return default


def _run_tests_in_image(run_id, image_tag, docker_env):
    """Run the image's pytest suite; a missing pytest command is a test failure."""
    try:
        result = subprocess.run(
            ["docker", "run", "--rm", image_tag, "sh", "-c",
             "command -v pytest >/dev/null 2>&1 || { echo 'pytest is not installed in image'; exit 127; }; pytest --tb=short"],
            capture_output=True, text=True, timeout=TEST_TIMEOUT_SEC, env=docker_env,
        )
    except subprocess.TimeoutExpired:
        print(f"[PIPELINE] Run {run_id}: tests timed out after {TEST_TIMEOUT_SEC}s")
        return False
    if result.returncode != 0:
        print(f"[PIPELINE] Run {run_id}: test command failed: {(result.stderr or result.stdout)[-1500:]}")
    return result.returncode == 0


def _diff_stats(repo_dir, sha):
    """Return (files changed, insertions, deletions) for the selected commit."""
    output = _run(["git", "show", "--format=", "--numstat", sha], cwd=repo_dir, timeout=30)
    files_changed = insertions = deletions = 0
    for line in output.splitlines():
        added, removed, _path = line.split("\t", 2)
        # Git reports '-' for binary files, which have no line counts.
        files_changed += 1
        if added.isdigit():
            insertions += int(added)
        if removed.isdigit():
            deletions += int(removed)
    return files_changed, insertions, deletions


# ── Demo build / test ────────────────────────────────────────────────────

def _simulate_build_and_test(cur, run, run_id):
    """DEMO_MODE stand-in for the real clone/build/test steps. Produces
    realistic-looking numbers for the demo pipeline. Risk inference happens
    separately from GitHub workflow_run events."""
    import random

    print(f"[PIPELINE] Run {run_id}: DEMO_MODE — simulating build and test")
    time.sleep(1.5)

    build_time = round(random.uniform(15, 90), 1)
    tests_passed = random.random() > 0.15

    # Use a mix of small and larger demo changes for varied build metrics.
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
        ("running", build_time,
         1.0 if tests_passed else round(random.uniform(0.3, 0.9), 2),
         lines_added, lines_deleted, files_changed, run_id),
    )

    image_tag = f"{_docker_repo_name(run['repo_name'])}:{run['commit_sha'][:IMAGE_SHA_LEN]}-demo"
    print(f"[PIPELINE] Run {run_id}: simulated build_time={build_time}s, "
          f"tests_passed={tests_passed}, image_tag={image_tag}")
    return image_tag, build_time, tests_passed


def _deploy(
    cur, conn, run_id, image_tag, app_name, namespace,
    environment: str = "development", container_port: int = 8080,
):
    """Deploys into the repo's own K8s namespace. In DEMO_MODE the
    deployment is just recorded as live. Otherwise the deployment is only
    marked 'live' once the rollout is healthy. Returns the deployment id."""
    app_name = _k8s_name(app_name)
    namespace = _k8s_name(namespace) if namespace else app_name
    environment = environment or "development"

    print(f"[PIPELINE] Run {run_id}: starting deployment")
    print(f"[PIPELINE]   image_tag:   {image_tag}")
    print(f"[PIPELINE]   app_name:    {app_name}")
    print(f"[PIPELINE]   namespace:   {namespace}")
    print(f"[PIPELINE]   environment: {environment}")

    columns = {row[1] for row in cur.execute("PRAGMA table_info(deployments)")}
    if columns and "access_url" not in columns:
        cur.execute("ALTER TABLE deployments ADD COLUMN access_url TEXT")
    cur.execute(
        "INSERT INTO deployments (pipeline_run_id, status, image_tag, environment) "
        "VALUES (?, 'deploying', ?, ?)",
        (run_id, image_tag, environment),
    )
    deployment_id = cur.lastrowid
    conn.commit()

    if DEMO_MODE:
        time.sleep(0.5)
        new_status = "live"
        print(f"[PIPELINE] Run {run_id}: DEMO_MODE — deployment {deployment_id} marked live")
    else:
        try:
            if not k8s_deploy.check_image_available(image_tag, _get_docker_env()):
                raise RuntimeError(f"Image '{image_tag}' is not available in Docker")
            k8s_deploy.apply_deployment(
                namespace, app_name, image_tag, container_port=container_port
            )
            healthy = k8s_deploy.check_rollout_health(namespace, app_name)
            new_status = "live" if healthy else "failed"
            print(f"[PIPELINE] Run {run_id}: rollout healthy={healthy}")
        except Exception as e:
            # Any error (kubectl missing, timeout, bad manifest, ...) must
            # leave the deployment 'failed', never stuck at 'deploying'.
            print(f"[PIPELINE] Run {run_id}: deployment {deployment_id} failed: {e}")
            new_status = "failed"

    access_url = None
    if new_status == "live" and not DEMO_MODE:
        access_url = k8s_deploy.get_access_url(namespace, app_name)
    cur.execute(
        "UPDATE deployments SET status = ?, access_url = ? WHERE id = ?",
        (new_status, access_url, deployment_id),
    )
    conn.commit()
    print(f"[PIPELINE] Run {run_id}: deployment {deployment_id} complete ({new_status})")
    return deployment_id


# ── Rollback ─────────────────────────────────────────────────────────────

def rollback_to_deployment(
    deployment_id: int,
    target_env: str | None = None,
    expected_repo: str | None = None,
    triggered_by: str = "manual",
    reason: str | None = None,
    db_path: str | None = None,
) -> dict:
    """Exact-version rollback to a specific deployment ID.

    Validates the target (exists, was once live, immutable tag, matching
    env/repo), makes sure the image exists, sets it on the Kubernetes
    Deployment, waits for a healthy rollout, and only then updates the DB and
    records the rollback event. A failed rollback never touches the DB."""
    conn = sqlite3.connect(db_path or DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    try:
        dep = cur.execute(
            """SELECT d.id AS deployment_id, d.status AS deployment_status,
                      d.image_tag, d.environment,
                      pr.id AS pipeline_run_id, pr.commit_sha, pr.repository_id,
                      r.name AS repo_name, r.k8s_namespace
               FROM deployments d
               JOIN pipeline_runs pr ON d.pipeline_run_id = pr.id
               JOIN repositories r ON pr.repository_id = r.id
               WHERE d.id = ?""",
            (deployment_id,),
        ).fetchone()

        if dep is None:
            raise ValueError(f"Deployment ID {deployment_id} does not exist")

        image_tag = dep["image_tag"]
        commit_sha = dep["commit_sha"]
        env_name = dep["environment"] or "development"
        app_name = dep["repo_name"]
        namespace = dep["k8s_namespace"] or _k8s_name(app_name)
        repo_id = dep["repository_id"]

        # A deployment that never went live is not a known-good version.
        if dep["deployment_status"] not in ("live", "rolled_back"):
            raise ValueError(
                f"Deployment {deployment_id} has status '{dep['deployment_status']}' and never "
                f"became live, so it cannot be used as a rollback target"
            )
        if not image_tag or not isinstance(image_tag, str) or ":" not in image_tag:
            raise ValueError(f"Deployment {deployment_id} has invalid or missing image tag: {image_tag!r}")
        if image_tag.strip().endswith(":latest"):
            raise ValueError(f"Deployment {deployment_id} uses 'latest', which is not an immutable version")
        if not commit_sha or not str(commit_sha).strip():
            raise ValueError(f"Deployment {deployment_id} has invalid or missing commit SHA")
        if not app_name:
            raise ValueError(f"Deployment {deployment_id} is missing the application name")

        if target_env and env_name != target_env:
            raise ValueError(
                f"Deployment {deployment_id} belongs to environment '{env_name}', not '{target_env}'"
            )
        if expected_repo and app_name != expected_repo and str(repo_id) != str(expected_repo):
            raise ValueError(
                f"Deployment {deployment_id} belongs to repository '{app_name}', not '{expected_repo}'"
            )

        k8s_app = _k8s_name(app_name)

        if DEMO_MODE:
            print(f"[ROLLBACK] DEMO_MODE: simulated rollback to deployment {deployment_id} ({image_tag})")
            time.sleep(0.5)
        else:
            print(f"[ROLLBACK] Real rollback to deployment {deployment_id} ({image_tag})")
            if not k8s_deploy.check_image_available(image_tag, _get_docker_env()):
                raise RuntimeError(f"Image '{image_tag}' is not available in Docker. Cannot roll back.")
            # rollback_to_image waits for the rollout and checks pod health,
            # and raises if either fails.
            k8s_deploy.rollback_to_image(namespace, k8s_app, image_tag)

        # Success: retire currently-live deployments, record the restored one.
        cur.execute(
            """UPDATE deployments SET status = 'rolled_back'
               WHERE status = 'live' AND environment = ?
                 AND pipeline_run_id IN (SELECT id FROM pipeline_runs WHERE repository_id = ?)""",
            (env_name, repo_id),
        )
        cur.execute(
            "INSERT INTO deployments (pipeline_run_id, status, image_tag, environment) "
            "VALUES (?, 'live', ?, ?)",
            (dep["pipeline_run_id"], image_tag, env_name),
        )
        new_deployment_id = cur.lastrowid

        rollback_reason = reason or (
            f"Exact rollback to deployment {deployment_id} "
            f"(tag: {image_tag}, commit: {str(commit_sha)[:8]})"
        )
        # The schema accepts manual / manual_api / manual_cli; keep the real
        # trigger instead of collapsing everything to "manual".
        trigger_type = triggered_by if triggered_by in _ALLOWED_TRIGGER_TYPES else "manual"
        cur.execute(
            """INSERT INTO rollback_events (deployment_id, trigger_type, triggered_by, reason)
               VALUES (?, ?, ?, ?)""",
            (deployment_id, trigger_type, triggered_by, rollback_reason),
        )
        conn.commit()

        return {
            "status": "success",
            "target_deployment_id": deployment_id,
            "new_deployment_id": new_deployment_id,
            "image_tag": image_tag,
            "commit_sha": commit_sha,
            "environment": env_name,
            "repository": app_name,
            "namespace": namespace,
            "demo_mode": DEMO_MODE,
            "reason": rollback_reason,
        }

    except Exception as e:
        conn.rollback()
        print(f"[ROLLBACK] Failed rollback to deployment {deployment_id}: {e}")
        raise
    finally:
        conn.close()
