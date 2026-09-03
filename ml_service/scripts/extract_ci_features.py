from pathlib import Path
import csv

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FILE = PROCESSED_DIR / "ci_features.csv"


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

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    repositories = [
        path
        for path in RAW_DIR.iterdir()
        if path.is_dir() and (path / ".git").exists()
    ]

    for repo in repositories:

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

    fieldnames = list(rows[0].keys())

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"CI features saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()