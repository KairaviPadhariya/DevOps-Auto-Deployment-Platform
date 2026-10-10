from pathlib import Path
import re
from repository_progress import (
    append_csv_rows,
    is_repository_complete,
    mark_repository_complete,
)

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
CLONED_DIR = BASE_DIR / "data" / "cloned"

OUTPUT_FILE = RAW_DIR / "docker_features.csv"


def find_dockerfiles(repo_path):

    return [
        path
        for path in repo_path.rglob("*")
        if path.is_file()
        and path.name.lower().startswith("dockerfile")
        and ".git" not in path.parts
    ]


def analyze_dockerfile(path):

    try:
        content = path.read_text(
            encoding="utf-8",
            errors="ignore"
        )
    except Exception:
        return {}

    lines = content.splitlines()

    features = {
        "dockerfile_lines": len(lines),
        "from_count": 0,
        "run_count": 0,
        "copy_count": 0,
        "add_count": 0,
        "env_count": 0,
        "expose_count": 0,
        "workdir_count": 0,
        "cmd_count": 0,
        "entrypoint_count": 0,
        "arg_count": 0,
        "base_image": "",
    }

    for line in lines:

        stripped = line.strip()

        if not stripped or stripped.startswith("#"):
            continue

        instruction = stripped.split()[0].upper()

        if instruction == "FROM":
            features["from_count"] += 1

            match = re.match(
                r"FROM\s+([^\s]+)",
                stripped,
                re.IGNORECASE
            )

            if match and not features["base_image"]:
                features["base_image"] = match.group(1)

        elif instruction == "RUN":
            features["run_count"] += 1

        elif instruction == "COPY":
            features["copy_count"] += 1

        elif instruction == "ADD":
            features["add_count"] += 1

        elif instruction == "ENV":
            features["env_count"] += 1

        elif instruction == "EXPOSE":
            features["expose_count"] += 1

        elif instruction == "WORKDIR":
            features["workdir_count"] += 1

        elif instruction == "CMD":
            features["cmd_count"] += 1

        elif instruction == "ENTRYPOINT":
            features["entrypoint_count"] += 1

        elif instruction == "ARG":
            features["arg_count"] += 1

    return features


def main():

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    repositories = [
        path
        for path in CLONED_DIR.iterdir()
        if path.is_dir() and (path / ".git").exists()
    ]

    for repo in repositories:

        if is_repository_complete("docker_features", repo.name, [OUTPUT_FILE]):
            print(f"[SKIP] Already processed: {repo.name}")
            continue

        rows = []

        dockerfiles = find_dockerfiles(repo)

        print(
            f"{repo.name}: "
            f"{len(dockerfiles)} Dockerfile(s)"
        )

        for dockerfile in dockerfiles:

            features = analyze_dockerfile(dockerfile)

            rows.append({
                "repository": repo.name,
                "dockerfile_path": str(
                    dockerfile.relative_to(repo)
                ),
                "dockerfile_exists": 1,
                **features
            })

        append_csv_rows(OUTPUT_FILE, rows)
        mark_repository_complete("docker_features", repo.name)


if __name__ == "__main__":
    main()
