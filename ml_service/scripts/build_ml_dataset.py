"""Audit source CSVs and build a labelled workflow-run dataset.

Run from any directory with: python ml_service/scripts/build_ml_dataset.py
The prediction unit is one GitHub Actions run (run_id + run_attempt).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "labelled_workflow_runs.csv"
AUDIT_FILE = PROCESSED_DIR / "dataset_audit_report.json"
TARGET = "workflow_failed"
LABELS = {"success": 0, "failure": 1}


def normalize_repository(value: object) -> str:
    value = str(value).strip().lower()
    value = re.sub(r"^https?://github\.com/", "", value)
    value = re.sub(r"^git@github\.com:", "", value)
    return value.removesuffix(".git").strip("/")


def csv_inventory() -> list[dict]:
    """Capture schemas and basic quality counts for source and processed CSVs."""
    inventory = []
    for folder in (RAW_DIR, PROCESSED_DIR):
        for path in sorted(folder.glob("*.csv")):
            try:
                frame = pd.read_csv(path, low_memory=False)
                inventory.append({
                    "file": str(path.relative_to(BASE_DIR)),
                    "rows": int(len(frame)),
                    "columns_count": int(len(frame.columns)),
                    "columns": list(frame.columns),
                    "dtypes": {key: str(value) for key, value in frame.dtypes.items()},
                    "missing_values": {key: int(value) for key, value in frame.isna().sum().items()},
                    "exact_duplicate_rows": int(frame.duplicated().sum()),
                })
            except Exception as exc:
                inventory.append({"file": str(path.relative_to(BASE_DIR)), "read_error": str(exc)})
    return inventory


def require_columns(frame: pd.DataFrame, columns: set[str], filename: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{filename} is missing required columns: {missing}")


def build() -> tuple[pd.DataFrame, dict]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    audit = {"source_inventory": csv_inventory(), "target": TARGET,
             "class_mapping": LABELS, "prediction_unit": "workflow run (run_id, run_attempt)"}

    runs = pd.read_csv(RAW_DIR / "github_action_runs.csv", dtype={"run_id": "string", "commit_hash": "string"}, low_memory=False)
    git = pd.read_csv(RAW_DIR / "git_history.csv", dtype={"commit_hash": "string"}, low_memory=False)
    require_columns(runs, {"repository", "commit_hash", "run_id", "run_attempt", "status", "conclusion", "started_at"}, "github_action_runs.csv")
    require_columns(git, {"repository", "commit_hash", "committer_date"}, "git_history.csv")

    runs["repository"] = runs["repository"].map(normalize_repository)
    git["repository"] = git["repository"].map(normalize_repository)
    runs["commit_hash"] = runs["commit_hash"].astype("string").str.strip().str.lower()
    git["commit_hash"] = git["commit_hash"].astype("string").str.strip().str.lower()
    runs["started_at"] = pd.to_datetime(runs["started_at"], errors="coerce", utc=True)
    if "updated_at" in runs.columns:
        runs["updated_at"] = pd.to_datetime(
            runs["updated_at"].astype("string"), errors="coerce", utc=True
        )
    else:
        # `updated_at` is an optional completion-time proxy in some exports.
        runs["updated_at"] = pd.Series(pd.NaT, index=runs.index, dtype="datetime64[ns, UTC]")
    git["committer_date"] = pd.to_datetime(git["committer_date"], errors="coerce", utc=True)

    identity = ["run_id", "run_attempt"]
    identity_duplicates = int(runs.duplicated(identity, keep=False).sum())
    if identity_duplicates:
        raise ValueError(f"Workflow run identity {identity} is not unique ({identity_duplicates} rows in duplicate groups).")
    git_keys = ["repository", "commit_hash"]
    duplicate_git_keys = int(git.duplicated(git_keys, keep=False).sum())
    if duplicate_git_keys:
        raise ValueError(f"Git history has ambiguous repository/commit keys ({duplicate_git_keys} rows in duplicate groups).")

    eligible = runs["status"].astype("string").str.lower().eq("completed") & runs["conclusion"].astype("string").str.lower().isin(LABELS)
    invalid_time = runs["started_at"].isna()
    keep = eligible & ~invalid_time
    excluded = runs.loc[~keep]
    result = runs.loc[keep].copy()
    result[TARGET] = result["conclusion"].astype("string").str.lower().map(LABELS).astype("int8")

    # Join commit-specific source features. Repo-only Docker/CI/repository snapshots are
    # intentionally not attached: the files have no commit/as-of timestamp proving what
    # configuration/metadata was known at each run's start.
    git_features = git.drop(columns=[c for c in ("repository", "commit_hash") if c in git.columns]).copy()
    result = result.merge(
        pd.concat([git[git_keys].reset_index(drop=True), git_features.reset_index(drop=True)], axis=1),
        on=git_keys, how="left", validate="many_to_one", indicator="_git_match",
    )
    result["git_features_matched"] = result.pop("_git_match").eq("both")

    # Recent commit counts use committer timestamps strictly before the run and omit
    # the target commit. Historical outcomes are included only after their recorded
    # updated_at time, which is the available completion-time proxy in this export.
    runs_for_history = runs.copy()
    runs_for_history["conclusion_norm"] = runs_for_history["conclusion"].astype("string").str.lower()
    records = []
    day_ns = 86_400_000_000_000
    git_by_repo = {}
    for repo, group in git.dropna(subset=["committer_date"]).groupby("repository", sort=False):
        ordered = group.sort_values("committer_date")
        git_by_repo[repo] = (ordered["committer_date"].astype("int64").to_numpy(),
                             dict(zip(ordered["commit_hash"], ordered["committer_date"].astype("int64"))))
    run_history_by_repo = {}
    completed_prior = runs_for_history[
        runs_for_history["updated_at"].notna()
        & runs_for_history["status"].astype("string").str.lower().eq("completed")
        & runs_for_history["conclusion_norm"].isin(LABELS)
    ].copy()
    completed_prior["history_label"] = completed_prior["conclusion_norm"].map(LABELS).astype("int8")
    for repo, group in completed_prior.groupby("repository", sort=False):
        ordered = group.sort_values("updated_at")
        times = ordered["updated_at"].astype("int64").to_numpy()
        labels = ordered["history_label"].to_numpy()
        run_history_by_repo[repo] = (times, np.cumsum(labels == 1), np.cumsum(labels == 0))

    for repo, target_group in result.groupby("repository", sort=False):
        commit_times, commit_time_by_sha = git_by_repo.get(repo, (np.array([], dtype="int64"), {}))
        history = run_history_by_repo.get(repo)
        for sha, start in target_group[["commit_hash", "started_at"]].itertuples(index=False, name=None):
            start_ns = pd.Timestamp(start).value
            right = int(np.searchsorted(commit_times, start_ns, side="left"))
            recent_counts = []
            for days in (7, 30):
                left = int(np.searchsorted(commit_times, start_ns - days * day_ns, side="left"))
                count = right - left
                target_commit_time = commit_time_by_sha.get(sha)
                if target_commit_time is not None and start_ns - days * day_ns <= target_commit_time < start_ns:
                    count -= 1
                recent_counts.append(count)
            failure_count = success_count = 0
            if history:
                times, failure_cumulative, success_cumulative = history
                prior_end = int(np.searchsorted(times, start_ns, side="left"))
                if prior_end:
                    failure_count = int(failure_cumulative[prior_end - 1])
                    success_count = int(success_cumulative[prior_end - 1])
            records.append({
                "commits_last_7_days": recent_counts[0],
                "commits_last_30_days": recent_counts[1],
                "previous_workflow_failure_count": failure_count,
                "previous_workflow_success_count": success_count,
            })
    historical = pd.DataFrame(records, index=result.index)
    result = pd.concat([result, historical], axis=1)

    # Preserve actual identifiers and pre-run workflow metadata for auditing. Remove
    # only columns that are clearly post-run or redundant; they remain in raw sources.
    post_run = ["updated_at", "duration_seconds"]
    result = result.drop(columns=[c for c in post_run if c in result.columns])
    result = result.sort_values(["started_at", "repository", "run_id", "run_attempt"]).reset_index(drop=True)

    audit.update({
        "source_counts": {"workflow_runs": int(len(runs)), "git_history_rows": int(len(git))},
        "workflow_run_identity": {"keys": identity, "duplicate_rows_in_duplicate_groups": identity_duplicates},
        "labelled_dataset": {
            "rows": int(len(result)),
            "class_counts": {"success_0": int((result[TARGET] == 0).sum()), "failure_1": int((result[TARGET] == 1).sum())},
            "repositories": int(result["repository"].nunique()),
            "unique_repository_commit_groups": int(result[git_keys].drop_duplicates().shape[0]),
            "matched_git_rows": int(result["git_features_matched"].sum()),
            "unmatched_git_rows": int((~result["git_features_matched"]).sum()),
            "feature_columns_from_git": list(git_features.columns),
        },
        "excluded_runs": {
            "total": int(len(excluded)),
            "non_binary_or_non_completed": int((~eligible).sum()),
            "missing_started_at": int(invalid_time.sum()),
            "by_conclusion": {str(k): int(v) for k, v in excluded["conclusion"].fillna("<missing>").value_counts(dropna=False).items()},
            "policy": "Retain only completed runs with success/failure conclusion and a parseable start time; report all other outcomes here.",
        },
        "feature_timing_notes": [
            "Commit features are joined by normalized repository and commit SHA.",
            "Historical outcomes use only completed success/failure runs whose updated_at timestamp is strictly earlier than the target start; updated_at is a completion-time proxy because completed_at is absent from the export.",
            "Recent commit activity uses committer_date strictly before target start and excludes the target commit.",
            "Docker, CI, and repository_context snapshots were inspected but omitted because they lack commit/as-of timestamps proving availability at each target run start.",
            "Final conclusion, updated_at, duration, and job outcome aggregates are not model features.",
        ],
    })
    return result, audit


def main() -> None:
    dataset, audit = build()
    dataset.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    AUDIT_FILE.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Saved labelled runs: {OUTPUT_FILE} ({len(dataset)} rows)")
    print(f"Saved data audit: {AUDIT_FILE}")
    print(json.dumps(audit["labelled_dataset"], indent=2))
    print(f"Excluded runs: {audit['excluded_runs']['total']}")


if __name__ == "__main__":
    main()
