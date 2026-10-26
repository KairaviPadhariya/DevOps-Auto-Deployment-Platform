"""Validate labelled_workflow_runs.csv and its audit report."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET = BASE_DIR / "data" / "processed" / "labelled_workflow_runs.csv"
AUDIT = BASE_DIR / "data" / "processed" / "dataset_audit_report.json"


def main() -> None:
    if not DATASET.is_file() or not AUDIT.is_file():
        raise FileNotFoundError("Build the labelled dataset first with scripts/build_ml_dataset.py")
    frame = pd.read_csv(DATASET, low_memory=False)
    report = json.loads(AUDIT.read_text(encoding="utf-8"))

    required = {"repository", "commit_hash", "run_id", "run_attempt", "started_at", "conclusion", "workflow_failed"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required fields: {missing}")
    identity = ["run_id", "run_attempt"]
    if frame[identity].isna().any().any():
        raise ValueError("Run identity contains null values")
    if frame.duplicated(identity).any():
        raise ValueError("Run identity is not unique")
    if frame["workflow_failed"].isna().any() or not set(frame["workflow_failed"].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only binary values 0/1")
    expected = frame["conclusion"].astype("string").str.lower().map({"success": 0, "failure": 1})
    if not expected.equals(frame["workflow_failed"].astype("int64")):
        raise ValueError("Target values do not agree with the recorded conclusions")
    if pd.to_datetime(frame["started_at"], errors="coerce", utc=True).isna().any():
        raise ValueError("Dataset contains missing or invalid run start timestamps")
    if int(report["labelled_dataset"]["rows"]) != len(frame):
        raise ValueError("Audit report row count does not match the dataset")
    if int(report["labelled_dataset"]["matched_git_rows"] + report["labelled_dataset"]["unmatched_git_rows"]) != len(frame):
        raise ValueError("Git match counts do not add up to the dataset row count")

    print("Dataset validation passed")
    print(f"Rows: {len(frame)}; repositories: {frame.repository.nunique()}; commit groups: {frame[['repository', 'commit_hash']].drop_duplicates().shape[0]}")
    print(f"Class counts: {frame.workflow_failed.value_counts().sort_index().to_dict()}")
    print(f"Git feature matches: {int(frame.git_features_matched.sum())}; unmatched: {int((~frame.git_features_matched).sum())}")


if __name__ == "__main__":
    main()
