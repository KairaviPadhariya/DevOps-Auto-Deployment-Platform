"""Leakage-audited workflow failure model comparison and evaluation.

Run from the repository root:
    python ml_service/models/04_train_compare_models.py

This script consumes the completed labelled workflow dataset. It never rebuilds
that dataset. Any failed timing/label check stops execution before model fitting.
"""
from __future__ import annotations

import hashlib
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_FILE = BASE_DIR / "data" / "processed" / "labelled_workflow_runs.csv"
AUDIT_FILE = BASE_DIR / "data" / "processed" / "dataset_audit_report.json"
RAW_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"
TARGET = "workflow_failed"
SEED = 42

NUMERIC_FEATURES = [
    "files_changed", "insertions", "deletions", "total_lines_changed",
    "is_merge_commit", "parent_count", "dockerfile_changed",
    "dependency_changed", "source_changed", "test_changed",
    "config_changed", "ci_cd_changed", "documentation_changed",
    "commit_message_length", "commits_last_7_days", "commits_last_30_days",
    "previous_workflow_failure_count", "previous_workflow_success_count",
]
CATEGORICAL_FEATURES = ["event"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
IDENTIFIER_OR_OUTCOME_COLUMNS = {
    "repository", "owner", "github_repo", "commit_hash", "run_id", "workflow_id",
    "run_attempt", "status", "conclusion", "started_at", "updated_at",
    "completed_at", "duration_seconds", "workflow_failed", "author_name",
    "committer_name", "parent_hash", "commit_message", "branch", "workflow_name",
    "git_features_matched",
}


def normalize_repository(value: object) -> str:
    value = str(value).strip().lower()
    value = re.sub(r"^https?://github\.com/", "", value)
    value = re.sub(r"^git@github\.com:", "", value)
    return value.removesuffix(".git").strip("/")


def _require(condition: bool | np.bool_, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Pre-training leakage/data check failed: {message}")


def verify_dataset_and_timing(frame: pd.DataFrame) -> dict:
    """Independently validate labels, feature timing, and historical aggregates."""
    if not DATASET_FILE.is_file() or not AUDIT_FILE.is_file():
        raise FileNotFoundError("Expected the completed labelled dataset and audit report.")
    audit = json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
    required = set(FEATURES) | {
        "repository", "commit_hash", "run_id", "run_attempt", "started_at",
        "conclusion", TARGET, "author_date", "committer_date",
    }
    _require(not (required - set(frame.columns)), f"dataset missing columns: {sorted(required - set(frame.columns))}")
    _require(not set(FEATURES).intersection(IDENTIFIER_OR_OUTCOME_COLUMNS), "allowlist contains an identifier/outcome field")
    _require(frame[["run_id", "run_attempt"]].notna().all().all(), "null run identity")
    _require(not frame.duplicated(["run_id", "run_attempt"]).any(), "duplicate workflow run identity")
    _require(frame[TARGET].notna().all() and set(frame[TARGET].unique()).issubset({0, 1}), "target is not binary")
    mapped = frame["conclusion"].astype("string").str.lower().map({"success": 0, "failure": 1})
    _require(mapped.equals(frame[TARGET].astype("int64")), "target does not match recorded conclusion")
    starts = pd.to_datetime(frame["started_at"], errors="coerce", utc=True)
    _require(starts.notna().all(), "invalid run start timestamp")
    _require(frame["status"].astype("string").str.lower().eq("completed").all(), "non-completed rows in labelled dataset")
    _require(int(audit["labelled_dataset"]["rows"]) == len(frame), "audit report row count mismatch")

    author_dates = pd.to_datetime(frame["author_date"], errors="coerce", utc=True)
    committer_dates = pd.to_datetime(frame["committer_date"], errors="coerce", utc=True)
    _require(not (author_dates.notna() & (author_dates > starts)).any(), "author_date occurs after run start")
    _require(not (committer_dates.notna() & (committer_dates > starts)).any(), "committer_date occurs after run start")

    runs = pd.read_csv(
        RAW_DIR / "github_action_runs.csv",
        dtype={"run_id": "string", "run_attempt": "string"}, low_memory=False,
    )
    runs["repository"] = runs["repository"].map(normalize_repository)
    runs["conclusion_norm"] = runs["conclusion"].astype("string").str.lower()
    runs["started_at"] = pd.to_datetime(runs["started_at"], errors="coerce", utc=True)
    runs["updated_at"] = pd.to_datetime(runs["updated_at"], errors="coerce", utc=True)
    runs["duration_seconds"] = pd.to_numeric(runs["duration_seconds"], errors="coerce")
    raw_identity = runs.set_index(["run_id", "run_attempt"], drop=False)
    _require(raw_identity.index.is_unique, "raw run identity is not unique")
    joined = raw_identity.loc[pd.MultiIndex.from_frame(frame[["run_id", "run_attempt"]])]
    _require(
        joined["conclusion_norm"].to_numpy().tolist() == frame["conclusion"].astype("string").str.lower().to_list(),
        "labelled rows do not map back to raw run records",
    )

    # The source does not contain completed_at. Confirm updated_at is the recorded
    # completion proxy by comparing it with started_at + extracted duration.
    completion_delta = (joined["updated_at"] - joined["started_at"]).dt.total_seconds()
    proxy_error = (completion_delta - joined["duration_seconds"]).abs()
    _require(proxy_error.notna().all() and float(proxy_error.max()) == 0.0, "updated_at does not match started_at + duration for labeled runs")

    # Independently rebuild as-of historical counts for validation only. Source
    # events qualify only when their completion proxy is strictly before prediction.
    eligible_history = runs[
        runs["status"].astype("string").str.lower().eq("completed")
        & runs["conclusion_norm"].isin(["success", "failure"])
        & runs["updated_at"].notna()
    ].copy()
    history_index = {}
    for repo, group in eligible_history.groupby("repository", sort=False):
        order = group.sort_values("updated_at")
        times = order["updated_at"].astype("int64").to_numpy()
        y = order["conclusion_norm"].eq("failure").to_numpy()
        history_index[repo] = (times, np.cumsum(y), np.cumsum(~y))
    starts_ns = starts.astype("int64").to_numpy()
    expected_failure = np.zeros(len(frame), dtype=np.int64)
    expected_success = np.zeros(len(frame), dtype=np.int64)
    for repo, indices in frame.groupby("repository", sort=False).groups.items():
        index = np.asarray(list(indices), dtype=np.int64)
        hist = history_index.get(repo)
        if hist is None:
            continue
        times, fail_cs, success_cs = hist
        ends = np.searchsorted(times, starts_ns[index], side="left")
        valid = ends > 0
        expected_failure[index[valid]] = fail_cs[ends[valid] - 1]
        expected_success[index[valid]] = success_cs[ends[valid] - 1]
    _require(np.array_equal(expected_failure, frame["previous_workflow_failure_count"].to_numpy()), "failure history includes future/self outcomes or is inconsistent")
    _require(np.array_equal(expected_success, frame["previous_workflow_success_count"].to_numpy()), "success history includes future/self outcomes or is inconsistent")

    # Independently check recent commit counts against strict pre-run commit times,
    # excluding the target commit as specified by the dataset definition.
    git = pd.read_csv(RAW_DIR / "git_history.csv", dtype={"commit_hash": "string"}, low_memory=False)
    git["repository"] = git["repository"].map(normalize_repository)
    git["commit_hash"] = git["commit_hash"].astype("string").str.strip().str.lower()
    git["committer_date"] = pd.to_datetime(git["committer_date"], errors="coerce", utc=True)
    commit_index = {}
    for repo, group in git.dropna(subset=["committer_date"]).groupby("repository", sort=False):
        order = group.sort_values("committer_date")
        ns = order["committer_date"].astype("int64").to_numpy()
        by_sha = dict(zip(order["commit_hash"], ns))
        commit_index[repo] = (ns, by_sha)
    day_ns = 86_400_000_000_000
    expected7 = np.zeros(len(frame), dtype=np.int64)
    expected30 = np.zeros(len(frame), dtype=np.int64)
    for repo, indices in frame.groupby("repository", sort=False).groups.items():
        data = commit_index.get(repo)
        if data is None:
            continue
        ns, by_sha = data
        for i in indices:
            start_ns = starts_ns[i]
            target_time = by_sha.get(str(frame.at[i, "commit_hash"]).lower())
            for days, out in ((7, expected7), (30, expected30)):
                left = np.searchsorted(ns, start_ns - days * day_ns, side="left")
                right = np.searchsorted(ns, start_ns, side="left")
                count = int(right - left)
                if target_time is not None and start_ns - days * day_ns <= target_time < start_ns:
                    count -= 1
                out[i] = count
    _require(np.array_equal(expected7, frame["commits_last_7_days"].to_numpy()), "7-day commit history is inconsistent with strict pre-run timing")
    _require(np.array_equal(expected30, frame["commits_last_30_days"].to_numpy()), "30-day commit history is inconsistent with strict pre-run timing")

    # Fail on target or post-run/identity data entering the explicit model allowlist.
    _require(not (set(FEATURES) & IDENTIFIER_OR_OUTCOME_COLUMNS), "target leakage via feature allowlist")
    _require(frame["event"].notna().all(), "workflow event missing")
    return {
        "status": "passed",
        "dataset_rows": int(len(frame)),
        "repositories": int(frame["repository"].nunique()),
        "repository_commit_groups": int(frame[["repository", "commit_hash"]].drop_duplicates().shape[0]),
        "git_matched_rows": int(frame["git_features_matched"].sum()),
        "git_unmatched_rows": int((~frame["git_features_matched"]).sum()),
        "author_date_after_start": 0,
        "committer_date_after_start": 0,
        "completion_proxy_max_abs_error_seconds": float(proxy_error.max()),
        "target_and_post_run_columns_in_allowlist": [],
        "historical_counts_recomputed_and_matched": True,
        "recent_commit_counts_recomputed_and_matched": True,
        "feature_allowlist": FEATURES,
        "excluded_columns": sorted(IDENTIFIER_OR_OUTCOME_COLUMNS - set(FEATURES)),
    }


def make_pipeline(model, scale_numeric: bool = False) -> Pipeline:
    numeric_steps: list[tuple[str, SimpleImputer | StandardScaler]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True))
    ]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def candidates() -> dict[str, tuple[object, bool]]:
    return {
        "dummy_prior": (DummyClassifier(strategy="prior"), False),
        "logistic_regression": (LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear", random_state=SEED), True),
        "random_forest": (RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=3,
            class_weight="balanced", random_state=SEED, n_jobs=-1,
        ), False),
        "gradient_boosting": (GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=SEED,
        ), False),
    }


def metric_report(model: Pipeline, x: pd.DataFrame, y: pd.Series) -> dict:
    pred = model.predict(x)
    probs_all = model.predict_proba(x)
    classes = list(model.named_steps["model"].classes_)
    positive_column = classes.index(1)
    probs = probs_all[:, positive_column]
    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())
    return {
        "n_runs": int(len(y)), "positive_failures": positives, "negative_successes": negatives,
        "precision_failure": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "recall_failure": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "f1_failure": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probs)) if positives and negatives else None,
        "average_precision": float(average_precision_score(y, probs)) if positives else None,
        "brier_score": float(brier_score_loss(y, probs)),
        "accuracy": float(accuracy_score(y, pred)),
        "confusion_matrix_labels_0_1": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def fit_and_report(name: str, specification: tuple[object, bool], train: pd.DataFrame,
                   y_train: pd.Series, evaluate: pd.DataFrame, y_evaluate: pd.Series) -> tuple[Pipeline, dict]:
    model, scale = specification
    pipeline = make_pipeline(model, scale)
    pipeline.fit(train[FEATURES], y_train)
    return pipeline, metric_report(pipeline, evaluate[FEATURES], y_evaluate)


def temporal_masks(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    times = pd.to_datetime(frame["started_at"], utc=True)
    unique_times = np.sort(times.unique())
    cut1 = unique_times[int(len(unique_times) * 0.70)]
    cut2 = unique_times[int(len(unique_times) * 0.85)]
    train = (times < cut1).to_numpy()
    validation = ((times >= cut1) & (times < cut2)).to_numpy()
    test = (times >= cut2).to_numpy()
    meta = {"ordering": "started_at UTC; equal timestamps stay in one partition",
            "train_end_exclusive": str(pd.Timestamp(cut1)),
            "validation_end_exclusive": str(pd.Timestamp(cut2)), "fractions_by_unique_timestamp": [0.70, 0.15, 0.15]}
    for name, mask in (("train", train), ("validation", validation), ("test", test)):
        part = frame.loc[mask]
        meta[name] = {"runs": int(len(part)), "failures": int(part[TARGET].sum()),
                      "successes": int((part[TARGET] == 0).sum()),
                      "repositories": int(part["repository"].nunique()),
                      "repository_commit_groups": int(part[["repository", "commit_hash"]].drop_duplicates().shape[0]),
                      "start_min": str(pd.to_datetime(part.started_at, utc=True).min()),
                      "start_max": str(pd.to_datetime(part.started_at, utc=True).max())}
        meta[name]["class_counts_by_repository"] = {
            str(repo): {"runs": int(len(group)), "failures": int(group[TARGET].sum()),
                        "successes": int((group[TARGET] == 0).sum())}
            for repo, group in part.groupby("repository", sort=True)
        }
    group_sets = [
        set((frame.loc[mask, "repository"].astype(str) + "::" + frame.loc[mask, "commit_hash"].astype(str)).unique())
        for mask in (train, validation, test)
    ]
    meta["repository_commit_groups_spanning_temporal_partitions"] = {
        "train_validation": len(group_sets[0] & group_sets[1]),
        "train_test": len(group_sets[0] & group_sets[2]),
        "validation_test": len(group_sets[1] & group_sets[2]),
        "groups_in_multiple_partitions": len((group_sets[0] & group_sets[1]) | (group_sets[0] & group_sets[2]) | (group_sets[1] & group_sets[2])),
        "runs_in_groups_spanning_partitions": int((
            (frame["repository"].astype(str) + "::" + frame["commit_hash"].astype(str))
            .isin((group_sets[0] & group_sets[1]) | (group_sets[0] & group_sets[2]) | (group_sets[1] & group_sets[2]))
        ).sum()),
    }
    return train, validation, test, meta


def group_masks(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    groups = frame["repository"].astype(str) + "::" + frame["commit_hash"].astype(str)
    unique = sorted(groups.unique(), key=lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest())
    holdout_count = max(1, int(round(len(unique) * 0.20)))
    holdout = set(unique[-holdout_count:])
    test = groups.isin(holdout).to_numpy()
    train = ~test
    meta = {"method": "deterministic SHA-256 ordering of repository::commit; final 20% of groups held out",
            "seed": None, "train_runs": int(train.sum()), "test_runs": int(test.sum()),
            "train_groups": int(groups[train].nunique()), "test_groups": int(groups[test].nunique()),
            "train_repositories": int(frame.loc[train, "repository"].nunique()),
            "test_repositories": int(frame.loc[test, "repository"].nunique()),
            "train_failures": int(frame.loc[train, TARGET].sum()), "test_failures": int(frame.loc[test, TARGET].sum()),
            "train_successes": int((frame.loc[train, TARGET] == 0).sum()),
            "test_successes": int((frame.loc[test, TARGET] == 0).sum()),
            "train_class_counts_by_repository": {
                str(repo): {"runs": int(len(group)), "failures": int(group[TARGET].sum()),
                            "successes": int((group[TARGET] == 0).sum())}
                for repo, group in frame.loc[train].groupby("repository", sort=True)
            },
            "test_class_counts_by_repository": {
                str(repo): {"runs": int(len(group)), "failures": int(group[TARGET].sum()),
                            "successes": int((group[TARGET] == 0).sum())}
                for repo, group in frame.loc[test].groupby("repository", sort=True)
            },
            "group_overlap": int(len(set(groups[train]) & set(groups[test])))}
    _require(meta["group_overlap"] == 0, "repository/commit group overlap")
    return train, test, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="run and save leakage/timing checks without training")
    parser.add_argument(
        "--reuse-verified-audit",
        action="store_true",
        help="reuse the saved passing audit when its recorded dataset hash still matches",
    )
    args = parser.parse_args()
    if not DATASET_FILE.is_file():
        raise FileNotFoundError(f"Missing completed dataset: {DATASET_FILE}")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATASET_FILE, dtype={"run_id": "string", "run_attempt": "string", "commit_hash": "string"}, low_memory=False)
    if "commit_message_length" not in frame:
        frame["commit_message_length"] = pd.to_numeric(frame["commit_message"].astype("string").str.len(), errors="coerce")
    else:
        # The input currently preserves the original message for auditing; model
        # selection derives only its pre-run character count.
        frame["commit_message_length"] = pd.to_numeric(frame["commit_message"].astype("string").str.len(), errors="coerce")

    # Leakage and timing checks are written before any estimator is fitted.
    # The raw source exports are sometimes not retained after producing a
    # validated dataset. In that case, reuse the prior audit only when the
    # dataset is byte-for-byte identical to the one recorded with that audit.
    if args.reuse_verified_audit:
        prior_metrics = json.loads((MODEL_DIR / "model_metrics.json").read_text(encoding="utf-8"))
        checks = json.loads((MODEL_DIR / "feature_timing_leakage_report.json").read_text(encoding="utf-8"))
        dataset_sha256 = hashlib.sha256(DATASET_FILE.read_bytes()).hexdigest()
        _require(checks.get("status") == "passed", "saved feature/timing audit did not pass")
        _require(
            dataset_sha256 == prior_metrics.get("dataset", {}).get("sha256"),
            "labelled dataset hash differs from the dataset recorded with the prior model",
        )
        _require(
            int(checks.get("dataset_rows", -1)) == len(frame)
            == int(prior_metrics.get("dataset", {}).get("rows", -2)),
            "saved audit row count differs from the labelled dataset",
        )
        print("Reusing the previously passed timing/leakage audit for the unchanged dataset.")
    else:
        checks = verify_dataset_and_timing(frame)
    (MODEL_DIR / "feature_timing_leakage_report.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print("Pre-training timing/leakage checks passed.")
    if args.check_only:
        print(json.dumps(checks, indent=2))
        return

    y = frame[TARGET].astype(int)
    temporal_train, temporal_validation, temporal_test, temporal_meta = temporal_masks(frame)
    for label, mask in (("temporal train", temporal_train), ("temporal validation", temporal_validation), ("temporal test", temporal_test)):
        _require(frame.loc[mask, TARGET].nunique() == 2, f"{label} does not contain both classes")

    results: dict = {
        "target": {"column": TARGET, "positive": 1, "negative": 0},
        "dataset": {"path": str(DATASET_FILE.relative_to(BASE_DIR)), "rows": int(len(frame)),
                    "class_counts": {"success_0": int((y == 0).sum()), "failure_1": int((y == 1).sum())},
                    "repositories": int(frame.repository.nunique()),
                    "repository_commit_groups": int(frame[["repository", "commit_hash"]].drop_duplicates().shape[0]),
                    "sha256": hashlib.sha256(DATASET_FILE.read_bytes()).hexdigest(),
                    "class_counts_by_repository": {
                        str(repo): {"runs": int(len(group)), "failures": int(group[TARGET].sum()),
                                    "successes": int((group[TARGET] == 0).sum())}
                        for repo, group in frame.groupby("repository", sort=True)
                    }},
        "software": {"scikit_learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
        "leakage_timing_check": checks,
        "primary_temporal_split": temporal_meta,
        "model_selection": "Highest temporal-validation average precision; ties broken by failure F1, then ROC-AUC.",
        "threshold_for_reported_classification_metrics": 0.5,
        "candidate_models": {},
        "model_configurations": {
            "dummy_prior": {"strategy": "prior"},
            "logistic_regression": {"max_iter": 2000, "class_weight": "balanced", "solver": "liblinear", "random_state": SEED},
            "random_forest": {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 3, "class_weight": "balanced", "random_state": SEED, "n_jobs": -1},
            "gradient_boosting": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 3, "random_state": SEED},
        },
    }

    specs = candidates()
    validation_scores = {}
    temporal_models = {}
    for name, spec in specs.items():
        pipeline, scores = fit_and_report(name, spec, frame.loc[temporal_train], y[temporal_train],
                                           frame.loc[temporal_validation], y[temporal_validation])
        temporal_models[name] = pipeline
        results["candidate_models"][name] = {"temporal_validation": scores}
        validation_scores[name] = scores
        print(f"Temporal validation {name}: AP={scores['average_precision']:.4f}, F1={scores['f1_failure']:.4f}, recall={scores['recall_failure']:.4f}")

    best_name = max(specs, key=lambda n: (
        validation_scores[n]["average_precision"] if validation_scores[n]["average_precision"] is not None else -1,
        validation_scores[n]["f1_failure"],
        validation_scores[n]["roc_auc"] if validation_scores[n]["roc_auc"] is not None else -1,
    ))
    results["selected_model"] = best_name

    # Commit-grouped evaluation, separate from temporal evaluation. All candidate
    # models are compared; repeated rows of a commit remain on one side.
    group_train, group_test, group_meta = group_masks(frame)
    _require(frame.loc[group_train, TARGET].nunique() == 2 and frame.loc[group_test, TARGET].nunique() == 2,
             "grouped evaluation split does not contain both classes")
    results["repository_commit_grouped_split"] = group_meta
    for name, spec in specs.items():
        grouped_model, scores = fit_and_report(name, spec, frame.loc[group_train], y[group_train],
                                               frame.loc[group_test], y[group_test])
        results["candidate_models"][name]["repository_commit_grouped"] = scores
        print(f"Grouped holdout {name}: AP={scores['average_precision']:.4f}, F1={scores['f1_failure']:.4f}, recall={scores['recall_failure']:.4f}")

    # Refit selected pipeline on temporal train + validation; final temporal test
    # is untouched by model selection.
    temporal_fit = temporal_train | temporal_validation
    final_pipeline = make_pipeline(*specs[best_name])
    final_pipeline.fit(frame.loc[temporal_fit, FEATURES], y[temporal_fit])
    results["temporal_test_selected_model"] = metric_report(final_pipeline, frame.loc[temporal_test, FEATURES], y[temporal_test])
    results["temporal_test_selected_model"]["fit_runs"] = int(temporal_fit.sum())
    print(f"Temporal test {best_name}: AP={results['temporal_test_selected_model']['average_precision']:.4f}, F1={results['temporal_test_selected_model']['f1_failure']:.4f}, recall={results['temporal_test_selected_model']['recall_failure']:.4f}")

    # Leave-one-repository-out checks on the selected model. ROC-AUC/AP are marked
    # undefined for one-class held-out repositories; those rows remain reported.
    heldout = {}
    oof_truth, oof_probability = [], []
    for repo in sorted(frame.repository.unique()):
        test = frame["repository"].eq(repo).to_numpy()
        train = ~test
        _require(frame.loc[train, TARGET].nunique() == 2, f"LOPO training side lacks both classes when holding out {repo}")
        repo_model = make_pipeline(*specs[best_name])
        repo_model.fit(frame.loc[train, FEATURES], y[train])
        heldout[repo] = metric_report(repo_model, frame.loc[test, FEATURES], y[test])
        probabilities = repo_model.predict_proba(frame.loc[test, FEATURES])[:, list(repo_model.named_steps["model"].classes_).index(1)]
        oof_truth.extend(y[test].tolist())
        oof_probability.extend(probabilities.tolist())
    oof_y = np.asarray(oof_truth, dtype=int)
    oof_p = np.asarray(oof_probability, dtype=float)
    results["held_out_repository_selected_model"] = {
        "method": "leave-one-repository-out; selected model; one-class folds retain accuracy/confusion and omit ROC-AUC",
        "repositories": heldout,
        "pooled_out_of_fold_runs": int(len(oof_y)),
        "pooled_failure_count": int(oof_y.sum()),
        "pooled_roc_auc": float(roc_auc_score(oof_y, oof_p)) if len(np.unique(oof_y)) == 2 else None,
        "pooled_average_precision": float(average_precision_score(oof_y, oof_p)) if oof_y.sum() else None,
        "repositories_with_both_classes": sum(1 for row in heldout.values() if row["positive_failures"] and row["negative_successes"]),
        "interpretation_limit": "Only 12 repositories; cross-repository estimates are noisy and are reported per repository.",
    }

    model_path = MODEL_DIR / "workflow_failure_model.joblib"
    joblib.dump(final_pipeline, model_path)
    results["artifact"] = str(model_path.relative_to(BASE_DIR))
    results["saved_at_utc"] = datetime.now(timezone.utc).isoformat()
    results["selection_note"] = "The saved pipeline is selected by temporal validation AP and fitted on temporal train+validation; its reported final temporal test was not used for selection. Grouped and held-out-repository results are separate generalization diagnostics."
    (MODEL_DIR / "model_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    feature_schema = {
        "target": {"name": TARGET, "positive_class": 1, "positive_meaning": "workflow failure", "negative_class": 0, "negative_meaning": "workflow success"},
        "prediction_unit": "individual GitHub Actions workflow run",
        "features": {
            "numeric": [{"name": name, "source": "git_history.csv or run-level history/commit message", "timing": "verified available before run start"} for name in NUMERIC_FEATURES],
            "categorical": [{"name": "event", "source": "github_action_runs.csv", "timing": "workflow trigger known before execution"}],
        },
        "preprocessing": {"numeric": "median imputation with missingness indicators; standard scaling for logistic regression", "categorical": "most-frequent imputation and one-hot encoding; unseen values ignored"},
        "excluded_from_model": sorted(IDENTIFIER_OR_OUTCOME_COLUMNS - set(FEATURES)),
        "model_selection": {"selected_model": best_name, "criterion": "temporal validation average precision", "threshold_reported": 0.5},
        "dataset": results["dataset"],
        "software": results["software"],
    }
    (MODEL_DIR / "feature_schema.json").write_text(json.dumps(feature_schema, indent=2), encoding="utf-8")
    print(f"Selected model: {best_name}")
    print(f"Saved pipeline: {model_path}")
    print(f"Saved metrics/schema/leakage report in {MODEL_DIR}")


if __name__ == "__main__":
    main()
