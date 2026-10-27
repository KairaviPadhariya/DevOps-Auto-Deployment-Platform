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
    test_pass_rate  REAL,
    build_time_sec  REAL,
    lines_added     INTEGER,
    lines_deleted   INTEGER,
    files_changed   INTEGER,
    risk_score      REAL,               -- 0.0 - 1.0, from ML service
    risk_explanation TEXT,              -- JSON blob of feature importances
    created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS deployments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    pipeline_run_id INTEGER NOT NULL REFERENCES pipeline_runs(id),
    status          TEXT CHECK(status IN ('deploying','live','rolled_back','failed')) DEFAULT 'deploying',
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
    rolled_back_at  DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_runs_repo ON pipeline_runs(repository_id);
CREATE INDEX IF NOT EXISTS idx_deploy_run ON deployments(pipeline_run_id);
CREATE INDEX IF NOT EXISTS idx_metrics_deploy ON metrics(deployment_id);
CREATE INDEX IF NOT EXISTS idx_deploy_env ON deployments(environment);
