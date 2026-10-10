from pathlib import Path
from repository_progress import (
    append_csv_rows,
    is_repository_complete,
    mark_repository_complete,
)

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
CLONED_DIR = BASE_DIR / "data" / "cloned"

OUTPUT_FILE = RAW_DIR / "ci_features.csv"


def find_workflows(repo_path):

    workflow_dir = repo_path / ".github" / "workflows"

    if not workflow_dir.exists():
        return []

    return [
        path
        for path in workflow_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".yml", ".yaml"}
    ]


def analyze_workflow(path):

    try:
        content = path.read_text(
            encoding="utf-8",
            errors="ignore"
        ).lower()
    except Exception:
        return {}

    return {
        "build_keyword": int("build" in content),
        "test_keyword": int("test" in content),
        "deploy_keyword": int("deploy" in content),
        "docker_keyword": int("docker" in content),
        "push_keyword": int("push" in content),
        "pull_request_trigger": int(
            "pull_request" in content
        ),
        "push_trigger": int(
            "\npush:" in content or "on: push" in content
        ),
    }


def main():

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    repositories = [
        path
        for path in CLONED_DIR.iterdir()
        if path.is_dir() and (path / ".git").exists()
    ]

    for repo in repositories:

        if is_repository_complete("ci_features", repo.name, [OUTPUT_FILE]):
            print(f"[SKIP] Already processed: {repo.name}")
            continue

        rows = []

        workflows = find_workflows(repo)

        if not workflows:

            rows.append({
                "repository": repo.name,
                "ci_cd_present": 0,
                "workflow_count": 0,
                "workflow_name": "",
                "workflow_path": "",
                "build_keyword": 0,
                "test_keyword": 0,
                "deploy_keyword": 0,
                "docker_keyword": 0,
                "push_keyword": 0,
                "pull_request_trigger": 0,
                "push_trigger": 0,
            })

            append_csv_rows(OUTPUT_FILE, rows)
            mark_repository_complete("ci_features", repo.name)
            continue

        for workflow in workflows:

            features = analyze_workflow(workflow)

            rows.append({
                "repository": repo.name,
                "ci_cd_present": 1,
                "workflow_count": len(workflows),
                "workflow_name": workflow.stem,
                "workflow_path": str(
                    workflow.relative_to(repo)
                ),
                **features
            })
        append_csv_rows(OUTPUT_FILE, rows)
        mark_repository_complete("ci_features", repo.name)


if __name__ == "__main__":
    main()
