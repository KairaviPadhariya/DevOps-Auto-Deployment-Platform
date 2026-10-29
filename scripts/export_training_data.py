#!/usr/bin/env python3
"""
Export Training Data — FR8
Exports labelled feature vectors from pipeline_runs for model retraining.
Each row has the features stored in risk_explanation and the outcome_label
(0 = healthy deployment, 1 = failed/rolled_back deployment).

Usage:
    python3 scripts/export_training_data.py [--db DB_PATH] [--output OUTPUT_CSV]
"""
import argparse
import csv
import json
import os
import sqlite3
import sys


def export_training_data(db_path: str, output_path: str) -> int:
    """Export labelled rows from pipeline_runs to CSV. Returns count of rows."""
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row

    rows = conn.execute("""
        SELECT pr.id, pr.repository_id, pr.commit_sha,
               pr.test_pass_rate, pr.build_time_sec,
               pr.lines_added, pr.lines_deleted, pr.files_changed,
               pr.risk_score, pr.risk_explanation, pr.outcome_label,
               pr.pushed_at, pr.created_at
        FROM pipeline_runs pr
        WHERE pr.outcome_label IS NOT NULL
          AND pr.risk_explanation IS NOT NULL
        ORDER BY pr.id
    """).fetchall()
    conn.close()

    if not rows:
        print("No labelled rows found in pipeline_runs.")
        return 0

    # Collect all feature keys across all rows
    all_feature_keys: set[str] = set()
    parsed_rows = []
    for row in rows:
        try:
            expl = json.loads(row["risk_explanation"])
            features = expl.get("features", {}) if isinstance(expl, dict) else {}
        except (ValueError, TypeError):
            features = {}
        all_feature_keys.update(features.keys())
        parsed_rows.append((dict(row), features))

    sorted_keys = sorted(all_feature_keys)
    base_columns = [
        "pipeline_run_id", "repository_id", "commit_sha",
        "test_pass_rate", "build_time_sec",
        "lines_added", "lines_deleted", "files_changed",
        "risk_score", "outcome_label",
    ]
    header = base_columns + sorted_keys

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row_dict, features in parsed_rows:
            base = [
                row_dict["id"], row_dict["repository_id"], row_dict["commit_sha"],
                row_dict["test_pass_rate"], row_dict["build_time_sec"],
                row_dict["lines_added"], row_dict["lines_deleted"], row_dict["files_changed"],
                row_dict["risk_score"], row_dict["outcome_label"],
            ]
            feat_vals = [features.get(k) for k in sorted_keys]
            writer.writerow(base + feat_vals)

    print(f"Exported {len(parsed_rows)} rows to {output_path}")
    return len(parsed_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export labelled training data from pipeline_runs")
    parser.add_argument("--db", default=os.getenv("DB_PATH", "db/platform.db"), help="SQLite DB path")
    parser.add_argument("--output", default="ml_service/data/training_export.csv", help="Output CSV path")
    args = parser.parse_args()
    count = export_training_data(args.db, args.output)
    sys.exit(0 if count > 0 else 1)
