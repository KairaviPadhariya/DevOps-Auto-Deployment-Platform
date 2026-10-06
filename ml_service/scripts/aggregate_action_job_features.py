
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

INPUT_FILE = RAW_DIR / "github_action_jobs.csv"
OUTPUT_FILE = RAW_DIR / "action_job_features.csv"


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required = {
        "repository", "commit_hash", "job_type",
        "status", "conclusion", "duration_seconds"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Only completed jobs have final outcomes.
    completed = df[df["status"] == "completed"].copy()

    job_types = ["build", "test", "deployment", "security"]
    summaries = []

    for job_type in job_types:
        subset = completed[completed["job_type"] == job_type]

        if subset.empty:
            continue

        grouped = subset.groupby(
            ["repository", "commit_hash"],
            dropna=False
        ).agg(
            job_count=("job_type", "size"),
            success_count=(
                "conclusion",
                lambda x: (x == "success").sum()
            ),
            failure_count=(
                "conclusion",
                lambda x: (x == "failure").sum()
            ),
            avg_duration_seconds=("duration_seconds", "mean"),
        ).reset_index()

        grouped = grouped.rename(columns={
            "job_count": f"{job_type}_job_count",
            "success_count": f"{job_type}_success_count",
            "failure_count": f"{job_type}_failure_count",
            "avg_duration_seconds": f"{job_type}_duration_seconds",
        })

        summaries.append(grouped)

    if not summaries:
        print("No completed jobs found.")
        return

    result = summaries[0]

    for summary in summaries[1:]:
        result = result.merge(
            summary,
            on=["repository", "commit_hash"],
            how="outer"
        )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Saved: {OUTPUT_FILE}")
    print(f"Rows: {len(result)}")
    print(f"Columns: {len(result.columns)}")


if __name__ == "__main__":
    main()
