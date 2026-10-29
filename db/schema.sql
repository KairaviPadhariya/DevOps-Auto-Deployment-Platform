-- Predictive Auto Deployment Platform
-- Schema matches SRS Section 8 (Database Design) / ER diagram
-- Works on SQLite (dev) with minor tweaks for PostgreSQL (prod)

CREATE TABLE IF NOT EXISTS repositories (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL,
    github_url      TEXT NOT NULL UNIQUE,
    webhook_secret  TEXT NOT NULL,
    has_dockerfile  BOOLEAN NOT NULL DEFAULT 0,
    k8s_namespace   TEXT,
    connected_at    DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    repository_id   INTEGER NOT NULL REFERENCES repositories(id),
    commit_sha      TEXT NOT NULL,
    commit_message  TEXT,
    pushed_at       DATETIME,
    build_status    TEXT CHECK(build_status IN ('pending','running','passed','failed')) DEFAULT 'pending',
    test_result     TEXT CHECK(test_result IN ('passed','failed','skipped')) DEFAULT NULL,
    test_pass_rate  REAL,
    build_time_sec  REAL,
    lines_added     INTEGER,
    lines_deleted   INTEGER,
    files_changed   INTEGER,
    risk_score      REAL,               -- 0.0 - 1.0, from ML service
    risk_explanation TEXT,              -- JSON blob of feature importances
    outcome_label   INTEGER,           -- 0=healthy, 1=failed/rolled_back (for training export)
    created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS deployments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    pipeline_run_id INTEGER NOT NULL REFERENCES pipeline_runs(id),
    status          TEXT CHECK(status IN ('deploying','live','rolled_back','failed','blocked')) DEFAULT 'deploying',
    deployed_at     DATETIME DEFAULT CURRENT_TIMESTAMP,
    image_tag       TEXT,
    environment     TEXT NOT NULL DEFAULT 'development',
    access_url      TEXT
);

CREATE TABLE IF NOT EXISTS metrics (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    deployment_id   INTEGER NOT NULL REFERENCES deployments(id),
    cpu_usage       REAL,
    memory_usage    REAL,
    error_rate      REAL,
    latency_ms      REAL,
    recorded_at     DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS rollback_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    deployment_id   INTEGER NOT NULL REFERENCES deployments(id),
    trigger_type    TEXT CHECK(trigger_type IN ('high_risk_score','anomaly_detected','manual','manual_api','manual_cli')) NOT NULL,
    triggered_by    TEXT,               -- 'system' or a user id, for manual rollbacks
    reason          TEXT,
    duration_sec    REAL,               -- seconds from anomaly detection to rollback complete
    rolled_back_at  DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- ML predictions are independent from platform build/deployment outcomes.
CREATE TABLE IF NOT EXISTS workflow_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repository_id INTEGER NOT NULL REFERENCES repositories(id),
    github_run_id TEXT NOT NULL,
    run_attempt INTEGER NOT NULL DEFAULT 1,
    commit_sha TEXT,
    workflow_name TEXT,
    prediction_status TEXT NOT NULL CHECK(prediction_status IN ('predicted','unavailable','not_predicted')),
    predicted_failure_probability REAL,
    predicted_failure INTEGER,
    risk_level TEXT,
    classification_threshold REAL,
    model_version TEXT,
    prediction_timestamp TEXT,
    prediction_source TEXT,
    prediction_error TEXT,
    actual_conclusion TEXT,
    actual_recorded_at TEXT,
    UNIQUE(repository_id, github_run_id, run_attempt)
);

CREATE INDEX IF NOT EXISTS idx_runs_repo ON pipeline_runs(repository_id);
CREATE INDEX IF NOT EXISTS idx_deploy_run ON deployments(pipeline_run_id);
CREATE INDEX IF NOT EXISTS idx_metrics_deploy ON metrics(deployment_id);
CREATE INDEX IF NOT EXISTS idx_workflow_predictions_repo_time ON workflow_predictions(repository_id, prediction_timestamp);
