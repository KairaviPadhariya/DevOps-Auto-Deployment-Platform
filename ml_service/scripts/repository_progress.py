"""Track repository extraction progress and safely append CSV rows."""

import csv
import json
from pathlib import Path


STATE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / ".progress"


def _state_path(script_name):
    return STATE_DIR / f"{script_name}.json"


def _load_state(script_name):
    path = _state_path(script_name)
    if not path.exists():
        return set()
    try:
        return set(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, TypeError):
        print(f"[WARNING] Could not read progress state: {path}")
        return set()


def is_repository_complete(script_name, repository, output_files):
    """Return true for recorded repositories or ones already represented in CSV."""
    if repository in _load_state(script_name):
        return True

    for output_file in output_files:
        path = Path(output_file)
        if not path.exists():
            continue
        try:
            with path.open("r", newline="", encoding="utf-8-sig") as file:
                if any(row.get("repository") == repository for row in csv.DictReader(file)):
                    return True
        except (OSError, csv.Error):
            print(f"[WARNING] Could not inspect existing output: {path}")
    return False


def mark_repository_complete(script_name, repository):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    completed = _load_state(script_name)
    completed.add(repository)
    path = _state_path(script_name)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(sorted(completed), indent=2), encoding="utf-8")
    temporary.replace(path)


def append_csv_rows(path, rows):
    """Append rows, preserving existing contents and avoiding exact duplicates."""
    path = Path(path)
    rows = list(rows)
    if not rows:
        return

    old_rows = []
    fields: list[str] = []
    if path.exists():
        with path.open("r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            fields = list(reader.fieldnames or [])
            old_rows = list(reader)

    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)

    def row_key(row):
        return tuple(str(row.get(field, "")) for field in fields)

    seen = {row_key(row) for row in old_rows}
    new_rows = []
    for row in rows:
        key = row_key(row)
        if key not in seen:
            seen.add(key)
            new_rows.append(row)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(old_rows)
        writer.writerows(new_rows)
    print(f"[SAVED] {path} (+{len(new_rows)} rows)")
