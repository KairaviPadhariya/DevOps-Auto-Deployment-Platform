
from pathlib import Path
from datetime import datetime
import pandas as pd


# ============================================================
# Paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

GIT_HISTORY_FILE = RAW_DIR / "git_history.csv"
DOCKER_FEATURES_FILE = RAW_DIR / "docker_features.csv"
CI_FEATURES_FILE = RAW_DIR / "ci_features.csv"

GITHUB_ACTION_RUNS_FILE = RAW_DIR / "github_action_runs.csv"
GITHUB_ACTION_JOBS_FILE = RAW_DIR / "github_action_jobs.csv"
ACTION_FEATURES_FILE = RAW_DIR / "action_job_features.csv"
HISTORICAL_FILE = RAW_DIR / "historical_features.csv"

# New extraction outputs
DEPLOYMENT_RECORDS_FILE = RAW_DIR / "deployment_records.csv"
DEPLOYMENT_STATUSES_FILE = RAW_DIR / "deployment_statuses.csv"
WORKFLOW_JOB_DETAILS_FILE = RAW_DIR / "workflow_job_details.csv"
REPOSITORY_CONTEXT_FILE = RAW_DIR / "repository_context.csv"

OUTPUT_FILE = PROCESSED_DIR / "deployment_prediction_dataset.csv"

KEYS = ["repository", "commit_hash"]


# ============================================================
# CSV utilities
# ============================================================

def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"[WARNING] File not found: {path}")
        return pd.DataFrame()

    try:
        df = pd.read_csv(path)
        if df.empty:
            print(f"[WARNING] CSV is empty: {path}")
        else:
            print(f"[INFO] Loaded {path.name}: {df.shape}")
        return df
    except Exception as exc:
        print(f"[WARNING] Could not read {path.name}: {exc}")
        return pd.DataFrame()


def normalize_repository(series):
    """Normalize common GitHub repository URL formats."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"^https?://github\.com/", "", regex=True)
        .str.replace(r"^git@github\.com:", "", regex=True)
        .str.replace(r"\.git$", "", regex=True)
        .str.strip("/")
        .str.lower()
    )


def normalize_keys(df):
    if df.empty:
        return df

    df = df.copy()

    if "repository" in df.columns:
        df["repository"] = normalize_repository(df["repository"])

    if "commit_hash" in df.columns:
        df["commit_hash"] = (
            df["commit_hash"].astype("string").str.strip().str.lower()
        )

    return df


def require_keys(df, name):
    if df.empty:
        return df

    missing = [key for key in KEYS if key not in df.columns]
    if missing:
        print(f"[WARNING] Skipping {name}: missing keys {missing}")
        return pd.DataFrame()

    return normalize_keys(df)


def drop_duplicate_keys(df, name):
    if df.empty:
        return df

    count = df.duplicated(KEYS).sum()
    if count:
        print(
            f"[WARNING] {name}: found {count} duplicate repository/commit "
            "rows; keeping the last row."
        )
        df = df.drop_duplicates(KEYS, keep="last")

    return df


def merge_features(base, features, name):
    """Merge commit-level features without multiplying rows."""
    if features.empty:
        print(f"[INFO] Skipping {name}: no data.")
        return base

    features = require_keys(features, name)
    if features.empty:
        return base

    features = drop_duplicate_keys(features, name)

    new_columns = [
        col for col in features.columns
        if col in KEYS or col not in base.columns
    ]
    features = features[new_columns]

    feature_columns = [col for col in features.columns if col not in KEYS]
    if not feature_columns:
        print(f"[INFO] Skipping {name}: no new columns.")
        return base

    return base.merge(
        features,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )


def merge_repository_features(base, features, name):
    """Merge repository-level features onto each commit."""
    if features.empty:
        print(f"[INFO] Skipping {name}: no data.")
        return base

    if "repository" not in features.columns:
        print(f"[WARNING] Skipping {name}: no repository column.")
        return base

    features = normalize_keys(features)
    features = features.dropna(subset=["repository"])
    features = features.drop_duplicates("repository", keep="last")

    new_columns = [
        col for col in features.columns
        if col == "repository" or col not in base.columns
    ]
    features = features[new_columns]

    if len(features.columns) <= 1:
        return base

    return base.merge(
        features,
        on="repository",
        how="left",
        validate="many_to_one",
    )


# ============================================================
# Generic aggregation helpers
# ============================================================

def numeric_mean(series):
    return pd.to_numeric(series, errors="coerce").mean()


def numeric_sum(series):
    return pd.to_numeric(series, errors="coerce").sum()


def count_unique(series):
    return series.nunique(dropna=True)


def safe_datetime(series):
    return pd.to_datetime(series, errors="coerce", utc=True)


# ============================================================
# GitHub Actions workflow-run aggregation
# ============================================================

def aggregate_runs(runs_df):
    if runs_df.empty:
        return pd.DataFrame()

    df = require_keys(runs_df, "GitHub Actions runs")
    if df.empty:
        return pd.DataFrame()

    if "run_id" in df.columns:
        df = df.drop_duplicates(
            ["repository", "commit_hash", "run_id"],
            keep="last",
        )

    conclusion = (
        df["conclusion"].fillna("").astype(str).str.lower()
        if "conclusion" in df.columns
        else pd.Series("", index=df.index)
    )

    status = (
        df["status"].fillna("").astype(str).str.lower()
        if "status" in df.columns
        else pd.Series("", index=df.index)
    )

    df["_success"] = conclusion.eq("success").astype(int)
    df["_failure"] = conclusion.eq("failure").astype(int)
    df["_cancelled"] = (
        conclusion.eq("cancelled") | status.eq("cancelled")
    ).astype(int)

    if "duration_seconds" in df.columns:
        df["_duration"] = pd.to_numeric(
            df["duration_seconds"], errors="coerce"
        )
    else:
        df["_duration"] = float("nan")

    return df.groupby(KEYS, dropna=False).agg(
        workflow_run_count=("repository", "size"),
        workflow_duration_seconds=("_duration", "mean"),
        workflow_success_count=("_success", "sum"),
        workflow_failure_count=("_failure", "sum"),
        workflow_cancelled_count=("_cancelled", "sum"),
    ).reset_index()


# ============================================================
# GitHub Actions job aggregation
# ============================================================

def aggregate_jobs(jobs_df):
    if jobs_df.empty:
        return pd.DataFrame()

    df = require_keys(jobs_df, "GitHub Actions jobs")
    if df.empty:
        return pd.DataFrame()

    if "job_id" in df.columns:
        df = df.drop_duplicates(
            ["repository", "commit_hash", "job_id"],
            keep="last",
        )

    if "status" in df.columns:
        status = df["status"].fillna("").astype(str).str.lower()
        completed = status.eq("completed")
        if completed.any():
            df = df[completed].copy()

    if df.empty or "job_type" not in df.columns:
        return pd.DataFrame()

    df["job_type"] = (
        df["job_type"].fillna("other").astype(str).str.lower().str.strip()
    )

    conclusion = (
        df["conclusion"].fillna("").astype(str).str.lower()
        if "conclusion" in df.columns
        else pd.Series("", index=df.index)
    )

    if "duration_seconds" in df.columns:
        duration = pd.to_numeric(
            df["duration_seconds"], errors="coerce"
        )
    elif {"started_at", "completed_at"}.issubset(df.columns):
        duration = (
            safe_datetime(df["completed_at"])
            - safe_datetime(df["started_at"])
        ).dt.total_seconds()
    else:
        duration = pd.Series(float("nan"), index=df.index)

    df["_duration"] = duration
    df["_success"] = conclusion.eq("success").astype(int)
    df["_failure"] = conclusion.eq("failure").astype(int)

    output = None

    for job_type in ["build", "test", "deployment", "security"]:
        subset = df[df["job_type"] == job_type]
        if subset.empty:
            continue

        grouped = subset.groupby(KEYS, dropna=False).agg(
            **{
                f"{job_type}_job_count": ("repository", "size"),
                f"{job_type}_success_count": ("_success", "sum"),
                f"{job_type}_failure_count": ("_failure", "sum"),
                f"{job_type}_duration_seconds": ("_duration", "mean"),
            }
        ).reset_index()

        if output is None:
            output = grouped
        else:
            output = output.merge(
                grouped, on=KEYS, how="outer", validate="one_to_one"
            )

    return output if output is not None else pd.DataFrame()


# ============================================================
# Deployment status aggregation
# ============================================================

def aggregate_deployment_statuses(statuses_df):
    """
    Aggregate status history per deployment.

    Expected fields include deployment_id and state.
    Extra fields are preserved only where useful for aggregation.
    """
    if statuses_df.empty:
        return pd.DataFrame()

    df = statuses_df.copy()

    if "deployment_id" not in df.columns:
        print("[WARNING] Deployment statuses have no deployment_id.")
        return pd.DataFrame()

    df["deployment_id"] = df["deployment_id"].astype("string")

    if "created_at" in df.columns:
        df["_status_time"] = safe_datetime(df["created_at"])
        df = df.sort_values("_status_time")

    if "state" in df.columns:
        df["_state"] = df["state"].fillna("").astype(str).str.lower()
    else:
        df["_state"] = ""

    result = df.groupby("deployment_id", dropna=False).agg(
        deployment_status_count=("_state", "size"),
        deployment_success_status_count=(
            "_state", lambda x: x.eq("success").sum()
        ),
        deployment_failure_status_count=(
            "_state", lambda x: x.eq("failure").sum()
        ),
        deployment_inactive_status_count=(
            "_state", lambda x: x.eq("inactive").sum()
        ),
    ).reset_index()

    # Latest status by timestamp, if timestamp exists.
    if "_status_time" in df.columns:
        latest = (
            df.dropna(subset=["_status_time"])
            .drop_duplicates("deployment_id", keep="last")
        )
        latest = latest[["deployment_id", "_state"]].rename(
            columns={"_state": "latest_deployment_state"}
        )
        result = result.merge(
            latest, on="deployment_id", how="left",
            validate="one_to_one",
        )

    return result


def aggregate_deployments(deployments_df, statuses_df):
    """
    Aggregate deployments to one row per repository/commit.

    Deployment status rows are first aggregated by deployment_id,
    then joined to deployments. This avoids row multiplication.
    """
    if deployments_df.empty:
        return pd.DataFrame()

    df = deployments_df.copy()

    if not {"repository", "commit_hash"}.issubset(df.columns):
        print(
            "[WARNING] Deployment records need repository and commit_hash "
            "to merge into the commit-level dataset."
        )
        return pd.DataFrame()

    df = normalize_keys(df)

    if "deployment_id" in df.columns:
        df["deployment_id"] = df["deployment_id"].astype("string")

    status_summary = aggregate_deployment_statuses(statuses_df)

    if (
        not status_summary.empty
        and "deployment_id" in df.columns
    ):
        df = df.merge(
            status_summary,
            on="deployment_id",
            how="left",
            validate="many_to_one",
        )

    if "deployment_id" in df.columns:
        df = df.drop_duplicates(
            ["repository", "commit_hash", "deployment_id"],
            keep="last",
        )

    # Numeric deployment-level values that can be summarized.
    numeric_candidates = [
        "deployment_duration_seconds",
        "deployment_status_count",
        "deployment_success_status_count",
        "deployment_failure_status_count",
        "deployment_inactive_status_count",
    ]

    agg_spec = {
        "deployment_count": ("repository", "size"),
    }

    for col in numeric_candidates:
        if col in df.columns:
            agg_spec[f"{col}_mean"] = (col, "mean")
            if col.endswith("_count") and col != "deployment_count":
                agg_spec[f"{col}_total"] = (col, "sum")

    result = df.groupby(KEYS, dropna=False).agg(**agg_spec).reset_index()

    # Add latest observed state per commit when available.
    if "latest_deployment_state" in df.columns:
        latest = (
            df.drop_duplicates(KEYS, keep="last")
            [KEYS + ["latest_deployment_state"]]
        )
        result = result.merge(
            latest, on=KEYS, how="left", validate="one_to_one"
        )

    # Preserve common environment information as a count.
    if "environment" in df.columns:
        env_count = df.groupby(KEYS)["environment"].nunique(
            dropna=True
        ).rename("deployment_environment_count").reset_index()

        result = result.merge(
            env_count, on=KEYS, how="left", validate="one_to_one"
        )

    return result


# ============================================================
# Workflow job details
# ============================================================

def aggregate_workflow_job_details(df):
    """
    Convert workflow job details to one row per repository/commit.

    Supports job_id, status, conclusion, duration_seconds,
    started_at, completed_at, and job_type when present.
    """
    if df.empty:
        return pd.DataFrame()

    df = require_keys(df, "Workflow job details")
    if df.empty:
        return pd.DataFrame()

    if "job_id" in df.columns:
        df = df.drop_duplicates(
            ["repository", "commit_hash", "job_id"],
            keep="last",
        )

    if "duration_seconds" in df.columns:
        df["_duration"] = pd.to_numeric(
            df["duration_seconds"], errors="coerce"
        )
    elif {"started_at", "completed_at"}.issubset(df.columns):
        df["_duration"] = (
            safe_datetime(df["completed_at"])
            - safe_datetime(df["started_at"])
        ).dt.total_seconds()
    else:
        df["_duration"] = float("nan")

    if "conclusion" in df.columns:
        conclusion = df["conclusion"].fillna("").astype(str).str.lower()
    else:
        conclusion = pd.Series("", index=df.index)

    if "status" in df.columns:
        status = df["status"].fillna("").astype(str).str.lower()
    else:
        status = pd.Series("", index=df.index)

    df["_success"] = conclusion.eq("success").astype(int)
    df["_failure"] = conclusion.eq("failure").astype(int)
    df["_completed"] = status.eq("completed").astype(int)

    result = df.groupby(KEYS, dropna=False).agg(
        detailed_job_count=("repository", "size"),
        detailed_job_success_count=("_success", "sum"),
        detailed_job_failure_count=("_failure", "sum"),
        detailed_job_completed_count=("_completed", "sum"),
        detailed_job_duration_seconds=("_duration", "mean"),
    ).reset_index()

    # Optional job-type summaries.
    if "job_type" in df.columns:
        df["_job_type"] = (
            df["job_type"].fillna("other").astype(str).str.lower()
        )

        for job_type in ["build", "test", "deployment", "security"]:
            subset = df[df["_job_type"] == job_type]
            if subset.empty:
                continue

            summary = subset.groupby(KEYS).agg(
                **{
                    f"detailed_{job_type}_job_count": (
                        "repository", "size"
                    ),
                    f"detailed_{job_type}_success_count": (
                        "_success", "sum"
                    ),
                    f"detailed_{job_type}_failure_count": (
                        "_failure", "sum"
                    ),
                    f"detailed_{job_type}_duration_seconds": (
                        "_duration", "mean"
                    ),
                }
            ).reset_index()

            result = result.merge(
                summary, on=KEYS, how="left", validate="one_to_one"
            )

    return result


# ============================================================
# Main dataset generation
# ============================================================

def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing feature files
    git_df = load_csv(GIT_HISTORY_FILE)
    docker_df = load_csv(DOCKER_FEATURES_FILE)
    ci_df = load_csv(CI_FEATURES_FILE)

    runs_df = load_csv(GITHUB_ACTION_RUNS_FILE)
    jobs_df = load_csv(GITHUB_ACTION_JOBS_FILE)
    action_features_df = load_csv(ACTION_FEATURES_FILE)
    historical_df = load_csv(HISTORICAL_FILE)

    # Load new raw extraction files
    deployment_df = load_csv(DEPLOYMENT_RECORDS_FILE)
    deployment_statuses_df = load_csv(DEPLOYMENT_STATUSES_FILE)
    workflow_details_df = load_csv(WORKFLOW_JOB_DETAILS_FILE)
    repository_context_df = load_csv(REPOSITORY_CONTEXT_FILE)

    # Git history is the base
    if git_df.empty:
        raise FileNotFoundError(
            f"Git history missing or empty: {GIT_HISTORY_FILE}\n"
            "Run the Git history extraction script first."
        )

    git_df = require_keys(git_df, "Git history")
    if git_df.empty:
        raise ValueError(
            "Git history must contain repository and commit_hash columns."
        )

    dataset = drop_duplicate_keys(git_df, "Git history").copy()
    print(f"\n[INFO] Base Git dataset: {dataset.shape}")

    # Docker features
    if not docker_df.empty:
        if "commit_hash" in docker_df.columns:
            dataset = merge_features(dataset, docker_df, "Docker features")
        else:
            dataset = merge_repository_features(
                dataset, docker_df, "Docker features"
            )

    # CI/CD features
    if not ci_df.empty:
        if "commit_hash" in ci_df.columns:
            dataset = merge_features(dataset, ci_df, "CI/CD features")
        else:
            dataset = merge_repository_features(
                dataset, ci_df, "CI/CD features"
            )

    # Workflow run aggregates
    dataset = merge_features(
        dataset,
        aggregate_runs(runs_df),
        "GitHub Actions run summary",
    )

    # Job aggregates: use precomputed features when available
    if not action_features_df.empty:
        dataset = merge_features(
            dataset,
            action_features_df,
            "GitHub Actions job features",
        )
    else:
        dataset = merge_features(
            dataset,
            aggregate_jobs(jobs_df),
            "GitHub Actions job summary",
        )

    # Historical features
    dataset = merge_features(
        dataset, historical_df, "Historical features"
    )

    # New deployment aggregates
    deployment_features = aggregate_deployments(
        deployment_df, deployment_statuses_df
    )
    dataset = merge_features(
        dataset, deployment_features, "Deployment features"
    )

    # New detailed workflow-job aggregates
    workflow_features = aggregate_workflow_job_details(
        workflow_details_df
    )
    dataset = merge_features(
        dataset, workflow_features, "Workflow job details"
    )

    # New repository-level context
    dataset = merge_repository_features(
        dataset, repository_context_df, "Repository context"
    )

    # Remove duplicate column names, if any
    dataset = dataset.loc[:, ~dataset.columns.duplicated()].copy()

    # Save
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    try:
        dataset.to_csv(OUTPUT_FILE, index=False)
        output_file = OUTPUT_FILE
    except PermissionError:
        # On Windows, an open CSV (for example in Excel) can prevent overwrite.
        # Preserve the generated dataset under a timestamped name in that case.
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = OUTPUT_FILE.with_name(
            f"{OUTPUT_FILE.stem}_{timestamp}{OUTPUT_FILE.suffix}"
        )
        dataset.to_csv(output_file, index=False)
        print(
            f"[WARNING] Could not overwrite {OUTPUT_FILE}. "
            "Close the file if it is open, then rerun to replace it."
        )

    print("\n[SUCCESS] Dataset generated.")
    print(f"[INFO] Output: {output_file}")
    print(f"[INFO] Rows: {len(dataset)}")
    print(f"[INFO] Columns: {len(dataset.columns)}")

    print("\n[INFO] Dataset columns:")
    for column in dataset.columns:
        print(f"  - {column}")

    print("\n[INFO] Missing values in top 20 columns:")
    print(
        dataset.isna()
        .sum()
        .sort_values(ascending=False)
        .head(20)
    )


if __name__ == "__main__":
    main()
