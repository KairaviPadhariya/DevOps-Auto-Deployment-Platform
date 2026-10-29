#!/usr/bin/env python3
"""
Compare Anomaly Detectors — FR12 Evaluation Script
Compares threshold-based and Isolation-Forest-based anomaly detectors
against historical metrics data, printing precision/recall tables.

Usage:
    python3 scripts/compare_anomaly_detectors.py [--db DB_PATH]
"""
import os
import sqlite3
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def load_metrics(db_path):
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """SELECT m.*, d.status AS deployment_status
           FROM metrics m
           JOIN deployments d ON m.deployment_id = d.id
           WHERE m.cpu_usage IS NOT NULL"""
    ).fetchall()
    conn.close()
    return rows


def threshold_check(row, thresholds):
    """Returns True if any threshold is exceeded."""
    for field, limit in thresholds.items():
        val = row[field]
        if val is not None and val > limit:
            return True
    return False


def isolation_forest_check(model, row):
    """Returns True if isolation forest flags the row as anomalous."""
    values = [
        row["cpu_usage"] or 0.0,
        row["memory_usage"] or 0.0,
        row["error_rate"] or 0.0,
        row["latency_ms"] or 0.0,
    ]
    return model.predict([values])[0] == -1


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Compare anomaly detection methods")
    parser.add_argument("--db", default=os.getenv("DB_PATH", "db/platform.db"))
    args = parser.parse_args()

    rows = load_metrics(args.db)
    if not rows:
        print("No metrics data found. Run the collector first.")
        return

    print(f"Loaded {len(rows)} metric samples\n")

    thresholds = {
        "cpu_usage": 0.9,
        "memory_usage": 250 * 1024 * 1024,
        "error_rate": 0.05,
        "latency_ms": 1000,
    }

    # Ground truth: deployment was rolled_back → that metric row was part of an anomaly
    labels = [1 if row["deployment_status"] == "rolled_back" else 0 for row in rows]
    positives = sum(labels)
    negatives = len(labels) - positives
    print(f"Ground truth: {positives} anomalous, {negatives} normal\n")

    # ── Threshold-based ──
    threshold_preds = [1 if threshold_check(row, thresholds) else 0 for row in rows]
    _report("Threshold-based", labels, threshold_preds)

    # ── Isolation Forest ──
    try:
        from sklearn.ensemble import IsolationForest
        data = [[r["cpu_usage"] or 0, r["memory_usage"] or 0, r["error_rate"] or 0, r["latency_ms"] or 0] for r in rows]
        if len(data) >= 20:
            model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
            model.fit(data)
            if_preds = [1 if isolation_forest_check(model, r) else 0 for r in rows]
            _report("Isolation Forest", labels, if_preds)
        else:
            print("Not enough data for Isolation Forest (need 20+)")
    except ImportError:
        print("scikit-learn not available; skipping Isolation Forest comparison")

    print("\n--- Summary ---")
    print("Threshold-based detection is the default fallback.")
    print("Isolation Forest is optional (ANOMALY_MODE=isolation_forest|both).")
    print("For small datasets, threshold-based rules are more interpretable and reliable.")


def _report(name, labels, preds):
    tp = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 1)
    fp = sum(1 for l, p in zip(labels, preds) if l == 0 and p == 1)
    fn = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 0)
    tn = sum(1 for l, p in zip(labels, preds) if l == 0 and p == 0)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / len(labels) if labels else 0
    print(f"=== {name} ===")
    print(f"  TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"  Precision: {precision:.3f}  Recall: {recall:.3f}  F1: {f1:.3f}  Accuracy: {accuracy:.3f}")
    print()


if __name__ == "__main__":
    main()
