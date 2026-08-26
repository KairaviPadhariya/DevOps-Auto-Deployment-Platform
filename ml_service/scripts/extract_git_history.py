from pathlib import Path
import subprocess
import csv
import re

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FILE = PROCESSED_DIR / "git_history.csv"


def run_git(repo_path, args):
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


def get_commits(repo_path):
    output = run_git(
        repo_path,
        [
            "log",
            "--all",
            "--reverse",
            "--pretty=format:%H%x1f%P%x1f%an%x1f%ad%x1f%cn%x1f%cd%x1f%s",
            "--date=iso"
        ]
    )

    commits = []

    for line in output.splitlines():
        parts = line.split("\x1f")

        if len(parts) != 7:
            continue

        commit_hash, parent_hash, author, author_date, committer, committer_date, message = parts

        commits.append({
            "commit_hash": commit_hash,
            "parent_hash": parent_hash,
            "author_name": author,
            "author_date": author_date,
            "committer_name": committer,
            "committer_date": committer_date,
            "commit_message": message
        })

    return commits


def get_commit_stats(repo_path, commit_hash):
    output = run_git(
        repo_path,
        ["show", "--format=", "--numstat", commit_hash]
    )

    files_changed = 0
    insertions = 0
    deletions = 0

    for line in output.splitlines():

        parts = line.split("\t")

        if len(parts) != 3:
            continue

        added, deleted, _ = parts

        try:
            added = int(added)
            deleted = int(deleted)
        except ValueError:
            # Binary file
            continue

        files_changed += 1
        insertions += added
        deletions += deleted

    return files_changed, insertions, deletions


def get_changed_files(repo_path, commit_hash):
    output = run_git(
        repo_path,
        [
            "diff-tree",
            "--no-commit-id",
            "--name-only",
            "-r",
            commit_hash
        ]
    )

    return [
        line.strip()
        for line in output.splitlines()
        if line.strip()
    ]


def classify_files(files):
    dockerfile_changed = 0
    dependency_changed = 0
    source_changed = 0
    test_changed = 0
    config_changed = 0
    ci_cd_changed = 0
    documentation_changed = 0

    dependency_names = {
        "requirements.txt",
        "requirements-dev.txt",
        "package.json",
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "pom.xml",
        "build.gradle",
        "go.mod",
        "go.sum",
        "cargo.toml",
        "cargo.lock",
        "composer.json",
        "gemfile",
    }

    source_extensions = {
        ".py", ".js", ".jsx", ".ts", ".tsx",
        ".java", ".c", ".cpp", ".cc", ".h",
        ".hpp", ".go", ".rs", ".php", ".rb",
        ".swift", ".kt", ".kts"
    }

    test_patterns = [
        "test",
        "tests",
        "__tests__",
        "spec"
    ]

    config_extensions = {
        ".yml", ".yaml", ".json", ".toml",
        ".ini", ".cfg", ".conf"
    }

    documentation_extensions = {
        ".md", ".rst", ".txt"
    }

    for file_path in files:

        path = Path(file_path)
        lower_path = file_path.lower()
        name = path.name.lower()

        # Docker
        if name.startswith("dockerfile"):
            dockerfile_changed = 1

        # Dependencies
        if name in dependency_names:
            dependency_changed = 1

        # Source
        if path.suffix.lower() in source_extensions:
            source_changed = 1

        # Tests
        if any(pattern in lower_path for pattern in test_patterns):
            test_changed = 1

        # Configuration
        if path.suffix.lower() in config_extensions:
            config_changed = 1

        # CI/CD
        if (
            ".github/workflows/" in lower_path
            or "github/workflows/" in lower_path
            or "/workflow/" in lower_path
            or "ci-cd" in lower_path
            or "cicd" in lower_path
        ):
            ci_cd_changed = 1

        # Documentation
        if path.suffix.lower() in documentation_extensions:
            documentation_changed = 1

    return {
        "dockerfile_changed": dockerfile_changed,
        "dependency_changed": dependency_changed,
        "source_changed": source_changed,
        "test_changed": test_changed,
        "config_changed": config_changed,
        "ci_cd_changed": ci_cd_changed,
        "documentation_changed": documentation_changed,
    }


def is_merge_commit(parent_hash):
    if not parent_hash:
        return False

    return len(parent_hash.split()) > 1


def process_repository(repo_path):

    repository_name = repo_path.name

    print(f"\nProcessing: {repository_name}")

    commits = get_commits(repo_path)

    print(f"Found {len(commits)} commits")

    rows = []

    for index, commit in enumerate(commits, start=1):

        commit_hash = commit["commit_hash"]

        files_changed, insertions, deletions = get_commit_stats(
            repo_path,
            commit_hash
        )

        changed_files = get_changed_files(
            repo_path,
            commit_hash
        )

        classifications = classify_files(changed_files)

        parent_hash = commit["parent_hash"]

        row = {
            "repository": repository_name,
            **commit,
            "is_merge_commit": int(is_merge_commit(parent_hash)),
            "parent_count": len(parent_hash.split()) if parent_hash else 0,
            "files_changed": files_changed,
            "insertions": insertions,
            "deletions": deletions,
            "total_lines_changed": insertions + deletions,
            **classifications,
        }

        rows.append(row)

        print(f"[{index}/{len(commits)}] {commit_hash[:8]}")

    return rows


def main():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []

    repositories = [
        path
        for path in RAW_DIR.iterdir()
        if path.is_dir() and (path / ".git").exists()
    ]

    print(f"Repositories found: {len(repositories)}")

    for repo in repositories:
        all_rows.extend(process_repository(repo))

    if not all_rows:
        print("No commit data found.")
        return

    fieldnames = list(all_rows[0].keys())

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
        writer.writerows(all_rows)

    print("\n================================")
    print("Git history extraction complete")
    print(f"Rows: {len(all_rows)}")
    print(f"Output: {OUTPUT_FILE}")
    print("================================")


if __name__ == "__main__":
    main()