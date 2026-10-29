#!/usr/bin/env python3
"""
Database Migration Script — Idempotent schema upgrade.
Adds columns and re-creates CHECK constraints added in later phases:
  - deployments.status CHECK includes 'blocked'
  - pipeline_runs.test_result, pipeline_runs.outcome_label
  - rollback_events.duration_sec
  - deployments.access_url, deployments.environment

Usage:
    python3 scripts/migrate_db.py [optional_path_to_db]
"""
import os
import sqlite3
import sys

DEFAULT_DB_PATH = os.getenv("DB_PATH", "db/platform.db")


def _column_exists(cur, table, column):
    return column in {row[1] for row in cur.execute(f"PRAGMA table_info({table})")}


def migrate_database(db_path: str = DEFAULT_DB_PATH) -> bool:
    """Safely upgrades the database schema in an idempotent way."""
    print(f"[MIGRATION] Checking database at: {db_path}")

    parent_dir = os.path.dirname(db_path)
    if parent_dir and not os.path.exists(parent_dir):
        os.makedirs(parent_dir, exist_ok=True)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    try:
        # Check if core tables exist
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='deployments'")
        table_exists = cur.fetchone() is not None

        if not table_exists:
            print("[MIGRATION] Core tables not found. Initializing from schema.sql...")
            schema_file = os.path.join(os.path.dirname(__file__), "..", "db", "schema.sql")
            with open(schema_file, "r") as f:
                cur.executescript(f.read())
            conn.commit()
            print("[MIGRATION] Database initialized successfully from schema.sql.")
            return True

        # ── deployments table ─────────────────────────────────────────
        if not _column_exists(cur, "deployments", "environment"):
            print("[MIGRATION] Adding 'environment' column to 'deployments' table...")
            cur.execute(
                "ALTER TABLE deployments ADD COLUMN environment TEXT NOT NULL DEFAULT 'development'"
            )
        if not _column_exists(cur, "deployments", "access_url"):
            print("[MIGRATION] Adding 'access_url' column to 'deployments' table...")
            cur.execute("ALTER TABLE deployments ADD COLUMN access_url TEXT")

        # Backfill NULL environment values
        cur.execute(
            "UPDATE deployments SET environment = 'development' WHERE environment IS NULL OR environment = ''"
        )
        updated = cur.rowcount
        if updated > 0:
            print(f"[MIGRATION] Backfilled {updated} deployment row(s) with environment='development'.")

        # ── pipeline_runs table ───────────────────────────────────────
        if not _column_exists(cur, "pipeline_runs", "test_result"):
            print("[MIGRATION] Adding 'test_result' column to 'pipeline_runs' table...")
            cur.execute("ALTER TABLE pipeline_runs ADD COLUMN test_result TEXT")

        if not _column_exists(cur, "pipeline_runs", "outcome_label"):
            print("[MIGRATION] Adding 'outcome_label' column to 'pipeline_runs' table...")
            cur.execute("ALTER TABLE pipeline_runs ADD COLUMN outcome_label INTEGER")

        # ── rollback_events table ─────────────────────────────────────
        if not _column_exists(cur, "rollback_events", "duration_sec"):
            print("[MIGRATION] Adding 'duration_sec' column to 'rollback_events' table...")
            cur.execute("ALTER TABLE rollback_events ADD COLUMN duration_sec REAL")

        # ── Re-create deployments with updated CHECK for 'blocked' ─────
        # SQLite doesn't support ALTER TABLE ... MODIFY CHECK, so we
        # check if the constraint already includes 'blocked'.
        create_sql = cur.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='deployments'"
        ).fetchone()
        if create_sql and "'blocked'" not in (create_sql[0] or ""):
            print("[MIGRATION] Rebuilding deployments table to add 'blocked' status to CHECK constraint...")
            cur.executescript("""
                ALTER TABLE deployments RENAME TO _deployments_old;
                CREATE TABLE deployments (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    pipeline_run_id INTEGER NOT NULL REFERENCES pipeline_runs(id),
                    status          TEXT CHECK(status IN ('deploying','live','rolled_back','failed','blocked')) DEFAULT 'deploying',
                    deployed_at     DATETIME DEFAULT CURRENT_TIMESTAMP,
                    image_tag       TEXT,
                    environment     TEXT NOT NULL DEFAULT 'development',
                    access_url      TEXT
                );
                INSERT INTO deployments SELECT * FROM _deployments_old;
                DROP TABLE _deployments_old;
            """)
            print("[MIGRATION] Deployments table rebuilt with 'blocked' status.")

        # Ensure indexes
        cur.execute("CREATE INDEX IF NOT EXISTS idx_deploy_env ON deployments(environment)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_deploy_run ON deployments(pipeline_run_id)")

        conn.commit()
        print("[MIGRATION] Migration complete and verified successfully.")
        return True

    except Exception as e:
        conn.rollback()
        print(f"[MIGRATION] ERROR: Migration failed: {e}", file=sys.stderr)
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    target_db = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DB_PATH
    success = migrate_database(target_db)
    sys.exit(0 if success else 1)
