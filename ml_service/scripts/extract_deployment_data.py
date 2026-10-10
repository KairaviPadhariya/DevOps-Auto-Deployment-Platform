import argparse
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from repository_progress import (
    append_csv_rows,
    is_repository_complete,
    mark_repository_complete,
)


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")

TOKEN = os.getenv("GITHUB_TOKEN")

API = "https://api.github.com"
HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}

if TOKEN:
    HEADERS["Authorization"] = f"Bearer {TOKEN}"


# ============================================================
# GitHub API helpers
# ============================================================

def api_get(url, params=None):
    """GET a GitHub API endpoint with basic rate-limit handling."""
    while True:
        response = requests.get(
            url,
            headers=HEADERS,
            params=params,
            timeout=30,
        )

        if response.status_code == 403 and response.headers.get(
            "X-RateLimit-Remaining"
        ) == "0":
            reset_time = int(
                response.headers.get("X-RateLimit-Reset", time.time() + 60)
            )
            wait_seconds = max(reset_time - int(time.time()), 1) + 2
            print(f"[RATE LIMIT] Waiting {wait_seconds} seconds...")
            time.sleep(wait_seconds)
            continue

        if response.status_code == 404:
            print(f"[INFO] Not found or inaccessible: {url}")
            return None

        if response.status_code == 403:
            print(f"[WARNING] Access denied: {url}")
            return None

        response.raise_for_status()
        return response.json()


def get_all_pages(url, params=None):
    """Fetch paginated API results."""
    results = []
    params = dict(params or {})
    params["per_page"] = 100
    page = 1

    while True:
        params["page"] = page
        data = api_get(url, params=params)

        if not data:
            break

        if not isinstance(data, list):
            break

        results.extend(data)

        if len(data) < 100:
            break

        page += 1

    return results


def write_csv(rows, filename):
    """Append collected records to data/raw without exact duplicates."""
    path = RAW_DIR / filename
    append_csv_rows(path, rows)


# ============================================================
# Deployment extraction
# ============================================================

def extract_deployments(repo):
    """
    Collect deployment records and their status histories.

    Deployment statuses may include success, failure, error,
    inactive, queued, or in_progress.
    """
    url = f"{API}/repos/{repo}/deployments"

    deployments = get_all_pages(url)
    deployment_rows = []
    status_rows = []

    for deployment in deployments:
        deployment_id = deployment.get("id")

        deployment_rows.append({
            "repository": repo,
            "deployment_id": deployment_id,
            "deployment_commit_hash": deployment.get("sha"),
            "deployment_ref": deployment.get("ref"),
            "deployment_task": deployment.get("task"),
            "deployment_environment": deployment.get("environment"),
            "deployment_created_at": deployment.get("created_at"),
            "deployment_updated_at": deployment.get("updated_at"),
            "deployment_creator": (
                deployment.get("creator") or {}
            ).get("login"),
            "deployment_description": deployment.get("description"),
            "deployment_payload": str(deployment.get("payload") or ""),
            "deployment_status": None,
            "deployment_duration_seconds": None,
            "rollback_performed": None,
            "rollback_reason": None,
        })

        statuses = get_all_pages(
            f"{API}/repos/{repo}/deployments/{deployment_id}/statuses"
        )

        for status in statuses:
            status_rows.append({
                "repository": repo,
                "deployment_id": deployment_id,
                "deployment_commit_hash": deployment.get("sha"),
                "deployment_environment": deployment.get("environment"),
                "deployment_created_at": deployment.get("created_at"),
                "status_id": status.get("id"),
                "deployment_status": status.get("state"),
                "status_created_at": status.get("created_at"),
                "status_updated_at": status.get("updated_at"),
                "status_description": status.get("description"),
                "status_log_url": status.get("log_url"),
                "status_environment_url": status.get("environment_url"),
                "status_creator": (
                    status.get("creator") or {}
                ).get("login"),
            })

        # Populate latest status and approximate elapsed time.
        if statuses:
            latest = max(
                statuses,
                key=lambda x: x.get("created_at") or "",
            )

            deployment_rows[-1]["deployment_status"] = latest.get("state")

            created = deployment.get("created_at")
            finished = latest.get("created_at")

            if created and finished:
                try:
                    start = pd.to_datetime(created, utc=True)
                    end = pd.to_datetime(finished, utc=True)
                    deployment_rows[-1][
                        "deployment_duration_seconds"
                    ] = (end - start).total_seconds()
                except Exception:
                    pass

    return deployment_rows, status_rows


# ============================================================
# Workflow and job extraction
# ============================================================

def extract_workflow_jobs(repo):
    """
    Collect workflow runs and jobs.

    Job names and conclusions can help identify test/build/deploy
    jobs, but do not guarantee that detailed test reports exist.
    """
    runs = get_all_pages(
        f"{API}/repos/{repo}/actions/runs",
        params={"per_page": 100},
    )

    job_rows = []

    for run in runs:
        run_id = run.get("id")

        jobs = get_all_pages(
            f"{API}/repos/{repo}/actions/runs/{run_id}/jobs"
        )

        for job in jobs:
            started = job.get("started_at")
            completed = job.get("completed_at")
            duration = None

            if started and completed:
                try:
                    start = pd.to_datetime(started, utc=True)
                    end = pd.to_datetime(completed, utc=True)
                    duration = (end - start).total_seconds()
                except Exception:
                    pass

            name = (job.get("name") or "").lower()

            if any(word in name for word in [
                "test", "pytest", "jest", "unittest",
                "integration", "e2e", "coverage"
            ]):
                job_type = "test"
            elif any(word in name for word in [
                "deploy", "release", "publish",
                "production", "staging"
            ]):
                job_type = "deployment"
            elif any(word in name for word in [
                "security", "codeql", "scan", "snyk"
            ]):
                job_type = "security"
            elif any(word in name for word in [
                "build", "docker", "compile", "package"
            ]):
                job_type = "build"
            else:
                job_type = "other"

            job_rows.append({
                "repository": repo,
                "commit_hash": run.get("head_sha"),
                "run_id": run_id,
                "workflow_name": run.get("name"),
                "workflow_path": run.get("path"),
                "workflow_event": run.get("event"),
                "workflow_run_attempt": run.get("run_attempt"),
                "workflow_run_status": run.get("status"),
                "workflow_run_conclusion": run.get("conclusion"),
                "workflow_run_created_at": run.get("created_at"),
                "workflow_run_updated_at": run.get("updated_at"),
                "job_id": job.get("id"),
                "job_name": job.get("name"),
                "job_type": job_type,
                "job_status": job.get("status"),
                "job_conclusion": job.get("conclusion"),
                "job_started_at": started,
                "job_completed_at": completed,
                "job_duration_seconds": duration,
                "job_html_url": job.get("html_url"),
            })

    return job_rows


# ============================================================
# Repository context
# ============================================================

def extract_repository_context(repo):
    """Collect basic repository metadata."""
    data = api_get(f"{API}/repos/{repo}")

    if not data:
        return []

    return [{
        "repository": repo,
        "description": data.get("description"),
        "primary_language": data.get("language"),
        "default_branch": data.get("default_branch"),
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
        "pushed_at": data.get("pushed_at"),
        "stargazers_count": data.get("stargazers_count"),
        "forks_count": data.get("forks_count"),
        "open_issues_count": data.get("open_issues_count"),
        "archived": data.get("archived"),
        "visibility": data.get("visibility"),
        "has_issues": data.get("has_issues"),
        "has_actions": data.get("has_actions"),
    }]


# ============================================================
# Main
# ============================================================

def read_repositories(args):
    """Read repositories from CLI arguments or a text file."""
    repos = list(args.repos or [])

    if args.repos_file:
        path = Path(args.repos_file)

        if path.exists():
            repos.extend(
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.strip().startswith("#")
            )
        else:
            print(f"[WARNING] Repository file not found: {path}")

    # Remove duplicates and normalize GitHub URLs.
    cleaned = []

    for repo in repos:
        repo = repo.strip().rstrip("/")

        if repo.startswith("https://github.com/"):
            repo = repo.replace("https://github.com/", "", 1)

        if repo.endswith(".git"):
            repo = repo[:-4]

        if repo.count("/") == 1:
            cleaned.append(repo)

    return sorted(set(cleaned))


def main():
    parser = argparse.ArgumentParser(
        description="Extract public GitHub deployment and workflow data."
    )

    parser.add_argument(
        "repos",
        nargs="*",
        help="Repositories in owner/repo format.",
    )

    parser.add_argument(
        "--repos-file",
        default=str(BASE_DIR / "scripts" / "repositories.txt"),
        help="Text file containing GitHub repository URLs.",
    )

    args = parser.parse_args()
    repositories = read_repositories(args)

    if not repositories:
        print("[ERROR] No repositories supplied.")
        print("Use owner/repo or create data/raw/repositories.txt")
        return

    if not TOKEN:
        print(
            "[WARNING] GITHUB_TOKEN not found. "
            "Unauthenticated API limits may apply."
        )

    all_deployments = []
    all_statuses = []
    all_jobs = []
    all_context = []
    completed_repositories = []

    for repo in repositories:
        output_files = [
            RAW_DIR / "deployment_records.csv",
            RAW_DIR / "deployment_statuses.csv",
            RAW_DIR / "workflow_job_details.csv",
            RAW_DIR / "repository_context.csv",
        ]
        if is_repository_complete("deployment_data", repo, output_files):
            print(f"[SKIP] Already processed: {repo}")
            continue

        print(f"\n[INFO] Processing {repo}")
        succeeded = True

        try:
            deployments, statuses = extract_deployments(repo)
            all_deployments.extend(deployments)
            all_statuses.extend(statuses)
        except Exception as exc:
            succeeded = False
            print(f"[ERROR] Deployment extraction failed: {exc}")

        try:
            all_jobs.extend(extract_workflow_jobs(repo))
        except Exception as exc:
            succeeded = False
            print(f"[ERROR] Workflow/job extraction failed: {exc}")

        try:
            all_context.extend(extract_repository_context(repo))
        except Exception as exc:
            succeeded = False
            print(f"[ERROR] Repository context failed: {exc}")

        if succeeded:
            completed_repositories.append(repo)

    write_csv(all_deployments, "deployment_records.csv")
    write_csv(all_statuses, "deployment_statuses.csv")
    write_csv(all_jobs, "workflow_job_details.csv")
    write_csv(all_context, "repository_context.csv")
    for repo in completed_repositories:
        mark_repository_complete("deployment_data", repo)

    print("\n[DONE] Extraction finished.")


if __name__ == "__main__":
    main()
