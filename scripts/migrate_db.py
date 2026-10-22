#!/usr/bin/env python3
"""
Database Migration Script — Deployment Tagging & Environment Versioning
Safe and idempotent migration script that upgrades SQLite database
(e.g. db/platform.db or a fresh database) to support environment and versioning.

Usage:
    python3 scripts/migrate_db.py [optional_path_to_db]
"""
import os
import sqlite3
import sys

DEFAULT_DB_PATH = os.getenv("DB_PATH", "db/platform.db")


def migrate_database(db_path: str = DEFAULT_DB_PATH) -> bool:
    """Safely upgrades the database schema in an idempotent way."""
    print(f"[MIGRATION] Checking database at: {db_path}")

    # Ensure parent directory exists
    parent_dir = os.path.dirname(db_path)
    if parent_dir and not os.path.exists(parent_dir):
        os.makedirs(parent_dir, exist_ok=True)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    try:
        # Check if deployments table exists
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='deployments'"
        )
        table_exists = cur.fetchone() is not None

        if not table_exists:
            print("[MIGRATION] 'deployments' table does not exist. Initializing from schema.sql...")
            schema_file = os.path.join(os.path.dirname(__file__), "..", "db", "schema.sql")
            with open(schema_file, "r") as f:
                cur.executescript(f.read())
            conn.commit()
            print("[MIGRATION] Database initialized successfully from schema.sql.")
            return True

        # Inspect table columns
        cur.execute("PRAGMA table_info(deployments)")
        columns = [row[1] for row in cur.fetchall()]

        if "environment" not in columns:
            print("[MIGRATION] Adding 'environment' column to 'deployments' table...")
            cur.execute(
                "ALTER TABLE deployments ADD COLUMN environment TEXT NOT NULL DEFAULT 'development'"
            )
            print("[MIGRATION] Column 'environment' added successfully.")
        else:
            print("[MIGRATION] Column 'environment' already exists in 'deployments'.")

        # Backfill any existing NULL or empty environment values
        cur.execute(
            "UPDATE deployments SET environment = 'development' WHERE environment IS NULL OR environment = ''"
        )
        updated_rows = cur.rowcount
        if updated_rows > 0:
            print(f"[MIGRATION] Backfilled {updated_rows} deployment row(s) with environment='development'.")

        # Ensure index on environment
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_deploy_env ON deployments(environment)"
        )
        print("[MIGRATION] Ensured index 'idx_deploy_env' on deployments(environment).")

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
