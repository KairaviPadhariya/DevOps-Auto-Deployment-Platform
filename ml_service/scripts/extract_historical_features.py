
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

GIT_FILE = DATA_DIR / "git_history.csv"
RUNS_FILE = DATA_DIR / "github_action_runs.csv"
OUTPUT_FILE = DATA_DIR / "historical_features.csv"


def main():
    git_df = pd.read_csv(GIT_FILE)
    runs_df = pd.read_csv(RUNS_FILE)

    git_df["author_date"] = pd.to_datetime(
        git_df["author_date"], errors="coerce", utc=True
    )

    runs_df["started_at"] = pd.to_datetime(
        runs_df["started_at"], errors="coerce", utc=True
    )

    git_df = git_df.dropna(
        subset=["repository", "commit_hash", "author_date"]
    )

    runs_df = runs_df.dropna(
        subset=["repository", "commit_hash", "started_at"]
    )

    # One event time per commit: earliest observed workflow start.
    run_times = runs_df.groupby(
        ["repository", "commit_hash"]
    )["started_at"].min().reset_index()

    commits = git_df.merge(
        run_times,
        on=["repository", "commit_hash"],
        how="left"
    )

    # Prediction timestamp: workflow start if present,
    # otherwise commit author timestamp.
    commits["prediction_time"] = commits["started_at"].fillna(
        commits["author_date"]
    )

    runs_df = runs_df.sort_values("started_at")

    records = []

    for _, commit in commits.iterrows():
        repo = commit["repository"]
        sha = commit["commit_hash"]
        time = commit["prediction_time"]

        prior_commits = commits[
            (commits["repository"] == repo)
            & (commits["prediction_time"] < time)
        ]

        prior_runs = runs_df[
            (runs_df["repository"] == repo)
            & (runs_df["started_at"] < time)
        ]

        # Exclude runs belonging to the current commit.
        prior_runs = prior_runs[
            prior_runs["commit_hash"] != sha
        ]

        last_7_days = time - pd.Timedelta(days=7)
        last_30_days = time - pd.Timedelta(days=30)

        recent_commits_7d = prior_commits[
            prior_commits["prediction_time"] >= last_7_days
        ]

        recent_commits_30d = prior_commits[
            prior_commits["prediction_time"] >= last_30_days
        ]

        completed = prior_runs[
            prior_runs["status"] == "completed"
        ]

        records.append({
            "repository": repo,
            "commit_hash": sha,
            "commits_last_7_days": len(recent_commits_7d),
            "commits_last_30_days": len(recent_commits_30d),
            "previous_workflow_failure_count":
                (completed["conclusion"] == "failure").sum(),
            "previous_workflow_success_count":
                (completed["conclusion"] == "success").sum(),
        })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Saved: {OUTPUT_FILE}")
    print(f"Rows: {len(result)}")


if __name__ == "__main__":
    main()
