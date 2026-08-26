from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

GIT_FILE = PROCESSED_DIR / "git_history.csv"
DOCKER_FILE = PROCESSED_DIR / "docker_features.csv"
CI_FILE = PROCESSED_DIR / "ci_features.csv"

OUTPUT_FILE = PROCESSED_DIR / "deployment_prediction_dataset.csv"


def main():

    print("Loading extracted data...")

    git_df = pd.read_csv(GIT_FILE)

    docker_df = pd.read_csv(DOCKER_FILE)
    ci_df = pd.read_csv(CI_FILE)

    # Docker and CI data are currently repository-level.
    # Aggregate them before joining with commit-level data.

    docker_summary = (
        docker_df
        .groupby("repository")
        .agg(
            dockerfile_exists=("dockerfile_exists", "max"),
            dockerfiles_count=("dockerfile_path", "count"),
            dockerfile_lines=("dockerfile_lines", "sum"),
            from_count=("from_count", "sum"),
            run_count=("run_count", "sum"),
            copy_count=("copy_count", "sum"),
            add_count=("add_count", "sum"),
            env_count=("env_count", "sum"),
            expose_count=("expose_count", "sum"),
            workdir_count=("workdir_count", "sum"),
            cmd_count=("cmd_count", "sum"),
            entrypoint_count=("entrypoint_count", "sum"),
            arg_count=("arg_count", "sum"),
        )
        .reset_index()
    )

    ci_summary = (
        ci_df
        .groupby("repository")
        .agg(
            ci_cd_present=("ci_cd_present", "max"),
            workflow_count=("workflow_count", "max"),
            build_keyword=("build_keyword", "max"),
            test_keyword=("test_keyword", "max"),
            deploy_keyword=("deploy_keyword", "max"),
            docker_keyword=("docker_keyword", "max"),
            push_keyword=("push_keyword", "max"),
            pull_request_trigger=("pull_request_trigger", "max"),
            push_trigger=("push_trigger", "max"),
        )
        .reset_index()
    )

    dataset = git_df.merge(
        docker_summary,
        on="repository",
        how="left"
    )

    dataset = dataset.merge(
        ci_summary,
        on="repository",
        how="left"
    )

    dataset.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n====================================")
    print("Dataset generated successfully")
    print(f"Rows: {len(dataset)}")
    print(f"Columns: {len(dataset.columns)}")
    print(f"Output: {OUTPUT_FILE}")
    print("====================================")


if __name__ == "__main__":
    main()