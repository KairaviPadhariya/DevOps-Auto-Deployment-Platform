import os
import csv
import time
import subprocess
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

import requests
from requests.exceptions import RequestException

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

TOKEN = os.getenv("GITHUB_TOKEN")

RAW_DIR = BASE_DIR / "data" / "raw"
CLONED_DIR = BASE_DIR / "data" / "cloned"

RUNS_OUTPUT = RAW_DIR / "github_action_runs.csv"
JOBS_OUTPUT = RAW_DIR / "github_action_jobs.csv"

API_BASE = "https://api.github.com"
HTTP_MAX_ATTEMPTS = 4
HTTP_RETRY_DELAY_SECONDS = 1

def headers():
    h = {
        "Accept": "application/vnd.github+json",
    }

    if TOKEN:
        h["Authorization"] = f"Bearer {TOKEN}"

    return h


def github_get(url, params=None):
    for attempt in range(1, HTTP_MAX_ATTEMPTS + 1):
        try:
            response = requests.get(
                url,
                headers=headers(),
                params=params,
                timeout=30
            )

            if response.status_code == 200:
                return response.json()

            # GitHub may temporarily throttle requests or return a server
            # error. Retry those responses with the same bounded backoff.
            retryable = (
                response.status_code == 429
                or response.status_code >= 500
            )
            if not retryable:
                print(f"[HTTP {response.status_code}] {url}")
                print(response.text[:300])
                return None

            detail = f"HTTP {response.status_code}"
            response_text = response.text[:300]

        except RequestException as error:
            # Includes truncated chunked responses (ChunkedEncodingError),
            # connection drops, and timeouts raised while reading the body.
            detail = f"{type(error).__name__}: {error}"
            response_text = ""

        if attempt == HTTP_MAX_ATTEMPTS:
            print(
                f"[ERROR] GitHub request failed after {attempt} attempts: "
                f"{url} ({detail})"
            )
            if response_text:
                print(response_text)
            return None

        delay = HTTP_RETRY_DELAY_SECONDS * (2 ** (attempt - 1))
        print(
            f"[RETRY {attempt}/{HTTP_MAX_ATTEMPTS - 1}] "
            f"{detail}; retrying in {delay}s: {url}"
        )
        time.sleep(delay)


def git_command(repo_path, args):
    result = subprocess.run(
        ["git", "-C", str(repo_path)] + args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if result.returncode != 0:
        return ""

    return result.stdout.strip()


def get_owner_repo(repo_path):
    remote = git_command(
        repo_path,
        ["config", "--get", "remote.origin.url"]
    )

    if not remote:
        return None, None

    remote = remote.strip()

    # HTTPS URL
    if remote.startswith("https://github.com/"):
        value = remote.replace(
            "https://github.com/",
            ""
        )

    # SSH URL
    elif remote.startswith("git@github.com:"):
        value = remote.replace(
            "git@github.com:",
            ""
        )

    else:
        return None, None

    value = value.rstrip("/")

    if value.endswith(".git"):
        value = value[:-4]

    parts = value.split("/")

    if len(parts) < 2:
        return None, None

    return parts[0], parts[1]


def duration_seconds(start, end):
    if not start or not end:
        return None

    try:
        start_dt = datetime.fromisoformat(
            start.replace("Z", "+00:00")
        )

        end_dt = datetime.fromisoformat(
            end.replace("Z", "+00:00")
        )

        return (
            end_dt - start_dt
        ).total_seconds()

    except Exception:
        return None



def classify_job(name):
    name = name.lower().replace("_", " ").replace("-", " ")

    if any(x in name for x in [
        "deploy", "deployment", "release",
        "publish", "production", "staging"
    ]):
        return "deployment"

    if any(x in name for x in [
        "test", "testing", "pytest", "jest",
        "unittest", "unit test", "integration",
        "e2e", "end to end"
    ]):
        return "test"

    if any(x in name for x in [
        "build", "docker", "compile", "package"
    ]):
        return "build"

    if any(x in name for x in [
        "security", "scan", "sast", "dependency check",
        "trivy", "codeql", "snyk"
    ]):
        return "security"

    return "other"

def get_all_workflow_runs(owner, repo):
    all_runs = []
    page = 1

    while True:
        url = (
            f"{API_BASE}/repos/"
            f"{owner}/{repo}/actions/runs"
        )

        data = github_get(
            url,
            {
                "per_page": 100,
                "page": page
            }
        )

        if not data:
            break

        runs = data.get(
            "workflow_runs",
            []
        )

        if not runs:
            break

        all_runs.extend(runs)

        print(
            f"  runs collected: "
            f"{len(all_runs)}"
        )

        if len(runs) < 100:
            break

        page += 1
        time.sleep(0.1)

    return all_runs


def get_jobs(owner, repo, run_id):
    all_jobs = []
    page = 1

    while True:
        url = (
            f"{API_BASE}/repos/"
            f"{owner}/{repo}/actions/"
            f"runs/{run_id}/jobs"
        )

        data = github_get(
            url,
            {
                "per_page": 100,
                "page": page
            }
        )

        if not data:
            break

        jobs = data.get(
            "jobs",
            []
        )

        if not jobs:
            break

        all_jobs.extend(jobs)

        if len(jobs) < 100:
            break

        page += 1

    return all_jobs


def process_repository(repo_path):
    repository = repo_path.name

    owner, repo = get_owner_repo(
        repo_path
    )

    if not owner or not repo:
        print(
            f"[SKIP] Cannot identify "
            f"{repository}"
        )
        return [], []

    print(
        f"\nProcessing Actions: "
        f"{owner}/{repo}"
    )

    runs = get_all_workflow_runs(
        owner,
        repo
    )

    run_rows = []
    job_rows = []

    for index, run in enumerate(
        runs,
        start=1
    ):
        run_id = run.get("id")

        started_at = run.get(
            "run_started_at"
        )

        updated_at = run.get(
            "updated_at"
        )

        run_rows.append({
            "repository": repository,
            "owner": owner,
            "github_repo": repo,

            "commit_hash": run.get(
                "head_sha"
            ),

            "run_id": run_id,

            "workflow_id": run.get(
                "workflow_id"
            ),

            "workflow_name": run.get(
                "name"
            ),

            "event": run.get(
                "event"
            ),

            "branch": run.get(
                "head_branch"
            ),

            "status": run.get(
                "status"
            ),

            "conclusion": run.get(
                "conclusion"
            ),

            "run_attempt": run.get(
                "run_attempt"
            ),

            "started_at": started_at,

            "updated_at": updated_at,

            "duration_seconds":
                duration_seconds(
                    started_at,
                    updated_at
                ),
        })

        jobs = get_jobs(
            owner,
            repo,
            run_id
        )

        for job in jobs:
            name = job.get(
                "name",
                ""
            )

            job_started = job.get(
                "started_at"
            )

            job_completed = job.get(
                "completed_at"
            )

            job_rows.append({
                "repository":
                    repository,

                "commit_hash":
                    run.get("head_sha"),

                "run_id":
                    run_id,

                "job_id":
                    job.get("id"),

                "job_name":
                    name,

                "job_type":
                    classify_job(name),

                "status":
                    job.get("status"),

                "conclusion":
                    job.get(
                        "conclusion"
                    ),

                "started_at":
                    job_started,

                "completed_at":
                    job_completed,

                "duration_seconds":
                    duration_seconds(
                        job_started,
                        job_completed
                    ),
            })

        print(
            f"  [{index}/{len(runs)}] "
            f"run {run_id}"
        )

    return run_rows, job_rows


def write_csv(path, rows):
    if not rows:
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(rows)


def main():
    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_runs = []
    all_jobs = []

    repositories = [
        path
        for path in CLONED_DIR.iterdir()
        if path.is_dir()
        and (path / ".git").exists()
    ]

    for repo_path in repositories:
        runs, jobs = (
            process_repository(
                repo_path
            )
        )

        all_runs.extend(runs)
        all_jobs.extend(jobs)

    write_csv(
        RUNS_OUTPUT,
        all_runs
    )

    write_csv(
        JOBS_OUTPUT,
        all_jobs
    )

    print("\n==========================")
    print("GitHub Actions extracted")
    print(
        f"Workflow runs: "
        f"{len(all_runs)}"
    )
    print(
        f"Jobs: {len(all_jobs)}"
    )
    print("==========================")


if __name__ == "__main__":
    main()
