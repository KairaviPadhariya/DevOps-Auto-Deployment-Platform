"""Convert the extracted deployment dataset into train_model.py's input format."""
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR.parent / "data" / "processed" / "deployment_prediction_dataset.csv"
DEFAULT_OUTPUT = SCRIPT_DIR.parent / "data" / "processed" / "training_ready.csv"


def derive_failure_labels(df: pd.DataFrame) -> tuple[pd.Series, list[str]]:
    """Use the first populated outcome signal per row and record its source."""
    labels = pd.Series(np.nan, index=df.index, dtype="float64")
    sources: list[str] = []

    count_columns = [
        "workflow_failure_count",
        "deployment_failure_status_count",
        "deployment_failure_count",
    ]
    conclusion_columns = [
        name for name in df.columns
        if "conclusion" in name.lower() and "failure" not in name.lower()
    ]
    for column in count_columns + conclusion_columns:
        if column not in df.columns:
            continue
        available = labels.isna() & df[column].notna()
        if not available.any():
            continue

        if column in count_columns:
            values = pd.to_numeric(df[column], errors="coerce")
            available &= values.notna()
            labels.loc[available] = (values.loc[available] > 0).astype(int)
        else:
            values = df[column].astype("string").str.strip().str.lower()
            failed = values.str.contains(
                r"fail|error|timed[_ -]?out|cancel", regex=True, na=False
            )
            succeeded = values.str.contains(r"success|succeed|passed|completed", regex=True, na=False)
            recognized = available & (failed | succeeded)
            labels.loc[recognized & failed] = 1
            labels.loc[recognized & ~failed & succeeded] = 0
            available = recognized

        if available.any():
            sources.append(f"{column} ({int(available.sum())} rows)")

    return labels, sources


def prepare(input_path: Path = DEFAULT_INPUT, output_path: Path = DEFAULT_OUTPUT) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    labels, sources = derive_failure_labels(df)
    if sources:
        print("Failure label source(s) used: " + ", ".join(sources))
    else:
        print("Failure label source(s) used: none")

    ready = pd.DataFrame(index=df.index)
    feature_sources = {
        "lines_added": "insertions",
        "lines_deleted": "deletions",
        "files_changed": "files_changed",
        "build_time_sec": "workflow_duration_seconds",
    }
    for target, source in feature_sources.items():
        ready[target] = pd.to_numeric(df[source], errors="coerce") if source in df else np.nan

    if "test_success_count" in df:
        passed = pd.to_numeric(df["test_success_count"], errors="coerce")
        if "test_failure_count" in df:
            failed = pd.to_numeric(df["test_failure_count"], errors="coerce")
            total = passed + failed
        elif "test_job_count" in df:
            total = pd.to_numeric(df["test_job_count"], errors="coerce")
        else:
            total = pd.Series(np.nan, index=df.index)
        rate = passed.div(total.where(total > 0))
        ready["test_pass_rate"] = rate.clip(0, 1).fillna(0.5)
    else:
        ready["test_pass_rate"] = 0.5

    if "commit_message" in df:
        ready["commit_message_length"] = df["commit_message"].fillna("").astype(str).str.len()
    else:
        ready["commit_message_length"] = 0

    ready["deploy_failed"] = labels
    ready = ready.dropna(subset=["deploy_failed"]).copy()
    ready["deploy_failed"] = ready["deploy_failed"].astype(int)

    # Fill sparse numeric features so all retained, labeled examples are trainable.
    for column in ready.columns.drop("deploy_failed"):
        values = pd.to_numeric(ready[column], errors="coerce")
        median = values.median()
        ready[column] = values.fillna(0 if pd.isna(median) else median)

    ready.to_csv(output_path, index=False)
    total_rows = len(ready)
    failed_pct = 100 * ready["deploy_failed"].mean() if total_rows else 0.0
    print(f"Saved {total_rows} labeled rows to {output_path}")
    print(f"Class balance: {failed_pct:.1f}% failed, {100 - failed_pct:.1f}% succeeded")
    return ready


if __name__ == "__main__":
    prepare()
