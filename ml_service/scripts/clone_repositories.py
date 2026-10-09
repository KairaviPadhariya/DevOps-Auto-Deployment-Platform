from pathlib import Path
import subprocess
import re

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_FILE = BASE_DIR / "scripts" / "repositories.txt"
CLONED_DIR = BASE_DIR / "data" / "cloned"


def get_repo_name(url: str) -> str:
    url = url.rstrip("/")
    name = url.split("/")[-1]

    if name.endswith(".git"):
        name = name[:-4]

    # Keep directory names safe for Windows
    return re.sub(r'[<>:"/\\|?*]', "_", name)


def clone_repository(url: str):
    repo_name = get_repo_name(url)
    destination = CLONED_DIR / repo_name

    if destination.exists():
        print(f"[SKIP] Already exists: {repo_name}")
        return

    print(f"[CLONE] {url}")

    result = subprocess.run(
        ["git", "clone", url, str(destination)],
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        print(f"[OK] Cloned: {repo_name}")
    else:
        print(f"[ERROR] Could not clone: {url}")
        print(result.stderr)


def main():
    CLONED_DIR.mkdir(parents=True, exist_ok=True)

    if not REPO_FILE.exists():
        print(f"Repository list not found: {REPO_FILE}")
        return

    with open(REPO_FILE, "r", encoding="utf-8") as file:
        repositories = [
            line.strip()
            for line in file
            if line.strip() and not line.startswith("#")
        ]

    print(f"Found {len(repositories)} repositories.")

    for url in repositories:
        clone_repository(url)


if __name__ == "__main__":
    main()
