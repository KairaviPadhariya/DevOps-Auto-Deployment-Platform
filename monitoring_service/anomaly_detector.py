"""
Anomaly Detector — Phase 4 (Week 6) → updated for full SRS compliance
Reads the latest metrics row for each live deployment and flags + rolls
back anything that crosses a configurable threshold (SRS FR12, FR13).

Supports ANOMALY_MODE=threshold|isolation_forest|both.

Run: python monitoring_service/anomaly_detector.py

Requires:
  - collector.py to be writing rows into the `metrics` table.
  - kubectl on PATH, pointing at the Minikube cluster.

Thresholds are configurable via environment variables:
  THRESHOLD_CPU_USAGE      — CPU cores (default 0.9)
  THRESHOLD_MEMORY_USAGE   — bytes (default 250 MB)
  THRESHOLD_ERROR_RATE     — fraction 0-1 (default 0.05 = 5%)
  THRESHOLD_LATENCY_MS     — milliseconds (default 1000 = 1s p95)
"""
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline_engine.k8s_deploy import rollback_deployment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [anomaly] %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

DB_PATH = os.getenv("DB_PATH", "db/platform.db")
CHECK_INTERVAL_SEC = int(os.getenv("CHECK_INTERVAL_SEC", "5"))
MAX_ROLLBACK_RETRIES = int(os.getenv("MAX_ROLLBACK_RETRIES", "3"))

# Anomaly detection mode: threshold | isolation_forest | both
ANOMALY_MODE = os.getenv("ANOMALY_MODE", "threshold").lower()

# Configurable thresholds — override via environment variables.
# NFR: rollback should happen within ~30s of an anomaly being detected,
# so keep CHECK_INTERVAL_SEC well under that.
THRESHOLDS = {
    "cpu_usage":    float(os.getenv("THRESHOLD_CPU_USAGE", "0.9")),         # cores
    "memory_usage": float(os.getenv("THRESHOLD_MEMORY_USAGE",
                                     str(250 * 1024 * 1024))),              # bytes (250 MB)
    "error_rate":   float(os.getenv("THRESHOLD_ERROR_RATE", "0.05")),       # 5% of requests
    "latency_ms":   float(os.getenv("THRESHOLD_LATENCY_MS", "1000")),       # 1s p95
}

# How old a metric row can be before we consider it "stale" and skip it.
# Prevents acting on metrics from minutes ago when the collector was paused.
STALENESS_SEC = int(os.getenv("METRIC_STALENESS_SEC", "120"))

# Track deployments we've already rolled back this session so we don't
# endlessly retry (protects against race conditions with the collector).
_rolled_back_ids: set[int] = set()

# Isolation Forest model (lazy-loaded)
_isolation_forest = None


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def is_anomalous(metric_row) -> list[str]:
    """Check whether a metric row exceeds any threshold.
    Returns a list of human-readable reason strings (empty = healthy)."""
    reasons = []
    for field, limit in THRESHOLDS.items():
        value = metric_row[field]
        if value is not None and value > limit:
            reasons.append(f"{field}={value:.4f} > {limit}")
    return reasons


def is_anomalous_isolation_forest(metric_row) -> list[str]:
    """Check whether a metric row is anomalous using Isolation Forest.
    Returns reasons if anomalous, empty list if normal."""
    global _isolation_forest
    if _isolation_forest is None:
        _isolation_forest = _train_isolation_forest()
        if _isolation_forest is None:
            return []  # Not enough data to train

    values = []
    for field in ["cpu_usage", "memory_usage", "error_rate", "latency_ms"]:
        val = metric_row[field]
        values.append(val if val is not None else 0.0)

    try:
        prediction = _isolation_forest.predict([values])[0]
        if prediction == -1:  # anomaly
            return [f"isolation_forest_anomaly(features={values})"]
    except Exception as e:
        log.warning("Isolation Forest prediction failed: %s", e)
    return []


def _train_isolation_forest():
    """Train an Isolation Forest on historical metrics data."""
    try:
        from sklearn.ensemble import IsolationForest
    except ImportError:
        log.warning("scikit-learn not available; Isolation Forest disabled")
        return None

    try:
        conn = get_db()
        rows = conn.execute(
            """SELECT cpu_usage, memory_usage, error_rate, latency_ms
               FROM metrics
               WHERE cpu_usage IS NOT NULL
               ORDER BY recorded_at DESC LIMIT 1000"""
        ).fetchall()
        conn.close()

        if len(rows) < 20:
            log.info("Not enough historical data (%d rows) to train Isolation Forest (need 20+)", len(rows))
            return None

        data = []
        for row in rows:
            data.append([
                row["cpu_usage"] or 0.0,
                row["memory_usage"] or 0.0,
                row["error_rate"] or 0.0,
                row["latency_ms"] or 0.0,
            ])

        model = IsolationForest(
            n_estimators=100,
            contamination=0.05,
            random_state=42,
        )
        model.fit(data)
        log.info("Trained Isolation Forest on %d metric samples", len(data))
        return model
    except Exception as e:
        log.error("Failed to train Isolation Forest: %s", e)
        return None


def check_anomaly(metric_row) -> list[str]:
    """Unified anomaly check based on ANOMALY_MODE."""
    if ANOMALY_MODE == "threshold":
        return is_anomalous(metric_row)
    elif ANOMALY_MODE == "isolation_forest":
        return is_anomalous_isolation_forest(metric_row)
    elif ANOMALY_MODE == "both":
        threshold_reasons = is_anomalous(metric_row)
        if_reasons = is_anomalous_isolation_forest(metric_row)
        return threshold_reasons + if_reasons
    else:
        return is_anomalous(metric_row)


def _is_metric_fresh(metric_row) -> bool:
    """Returns True if the metric was recorded recently enough to act on."""
    try:
        recorded = datetime.fromisoformat(metric_row["recorded_at"])
        if recorded.tzinfo is not None:
            cutoff = datetime.now(timezone.utc) - timedelta(seconds=STALENESS_SEC)
            return recorded >= cutoff
        else:
            # SQLite timestamps default to UTC naive datetimes
            cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=STALENESS_SEC)
            return recorded >= cutoff
    except (ValueError, TypeError):
        # If we can't parse the timestamp, treat it as fresh (safe default)
        return True


def _attempt_rollback(dep, reason_text, conn, cur):
    """FR13: Attempt kubectl rollback with up to MAX_ROLLBACK_RETRIES retries.
    Only mark deployment as 'rolled_back' after kubectl succeeds.
    On failure, record rollback_events row with failure reason."""
    dep_id = dep["deployment_id"]
    detection_time = time.monotonic()

    k8s_rollback_ok = False
    last_error = None

    if dep["k8s_namespace"]:
        for attempt in range(1, MAX_ROLLBACK_RETRIES + 1):
            try:
                log.info("  Executing kubectl rollout undo for %s/%s (attempt %d/%d)...",
                         dep["k8s_namespace"], dep["app_name"], attempt, MAX_ROLLBACK_RETRIES)
                rollback_deployment(dep["k8s_namespace"], dep["app_name"])
                log.info("  ✅ K8s rollback succeeded for %s/%s",
                         dep["k8s_namespace"], dep["app_name"])
                k8s_rollback_ok = True
                break
            except Exception as e:
                last_error = str(e)
                log.error("  ❌ kubectl rollback attempt %d/%d failed: %s",
                          attempt, MAX_ROLLBACK_RETRIES, e)
                if attempt < MAX_ROLLBACK_RETRIES:
                    time.sleep(1)
    else:
        # No namespace = no k8s rollback needed (e.g. demo mode or missing config)
        k8s_rollback_ok = True

    duration_sec = round(time.monotonic() - detection_time, 2)

    if k8s_rollback_ok:
        # Success: mark deployment as rolled_back
        cur.execute(
            """INSERT INTO rollback_events
               (deployment_id, trigger_type, triggered_by, reason, duration_sec)
               VALUES (?, 'anomaly_detected', 'system', ?, ?)""",
            (dep_id, reason_text, duration_sec),
        )
        cur.execute(
            "UPDATE deployments SET status = 'rolled_back' WHERE id = ?",
            (dep_id,),
        )
        conn.commit()
        log.info("  📝 DB updated: deployment %d → rolled_back, "
                 "rollback_event recorded (duration=%.2fs)", dep_id, duration_sec)
    else:
        # FR13: on failure, record rollback_events row with failure reason,
        # leave deployment status unchanged
        failure_reason = f"ROLLBACK_FAILED after {MAX_ROLLBACK_RETRIES} attempts: {last_error}; anomaly: {reason_text}"
        cur.execute(
            """INSERT INTO rollback_events
               (deployment_id, trigger_type, triggered_by, reason, duration_sec)
               VALUES (?, 'anomaly_detected', 'system', ?, ?)""",
            (dep_id, failure_reason, duration_sec),
        )
        conn.commit()
        log.warning("  ⚠️ Deployment %d: K8s rollback failed after %d retries — "
                     "status NOT changed, rollback_events row recorded with failure",
                     dep_id, MAX_ROLLBACK_RETRIES)


def run_forever():
    conn = get_db()
    cur = conn.cursor()
    cycle = 0

    log.info("Anomaly detector started, checking every %ds", CHECK_INTERVAL_SEC)
    log.info("Anomaly mode: %s", ANOMALY_MODE)
    log.info("Thresholds: %s", {k: f"{v:.4f}" for k, v in THRESHOLDS.items()})
    log.info("Metric staleness window: %ds", STALENESS_SEC)
    log.info("Max rollback retries: %d", MAX_ROLLBACK_RETRIES)

    while True:
        cycle += 1
        try:
            live_deployments = cur.execute(
                """SELECT d.id as deployment_id, r.k8s_namespace, r.name as app_name
                   FROM deployments d
                   JOIN pipeline_runs pr ON d.pipeline_run_id = pr.id
                   JOIN repositories r ON pr.repository_id = r.id
                   WHERE d.status = 'live'"""
            ).fetchall()

            log.info("--- Cycle %d: %d live deployment(s) ---",
                     cycle, len(live_deployments))

            for dep in live_deployments:
                dep_id = dep["deployment_id"]

                # Guard: don't re-rollback something we already handled
                if dep_id in _rolled_back_ids:
                    log.info("  Deployment %d: already rolled back this session, skipping",
                             dep_id)
                    continue

                try:
                    latest = cur.execute(
                        """SELECT * FROM metrics WHERE deployment_id = ?
                           ORDER BY recorded_at DESC LIMIT 1""",
                        (dep_id,),
                    ).fetchone()

                    if latest is None:
                        log.info("  Deployment %d (%s/%s): no metrics yet, skipping",
                                 dep_id, dep["k8s_namespace"], dep["app_name"])
                        continue

                    # Skip stale metrics
                    if not _is_metric_fresh(latest):
                        log.info("  Deployment %d: latest metric is stale "
                                 "(recorded_at=%s), skipping",
                                 dep_id, latest["recorded_at"])
                        continue

                    reasons = check_anomaly(latest)
                    if not reasons:
                        log.info("  Deployment %d (%s/%s): HEALTHY",
                                 dep_id, dep["k8s_namespace"], dep["app_name"])
                        continue

                    reason_text = "; ".join(reasons)
                    log.warning(
                        "🚨 ANOMALY on deployment %d (%s/%s): %s",
                        dep_id, dep["k8s_namespace"],
                        dep["app_name"], reason_text,
                    )

                    # Mark this deployment so we don't keep retrying
                    _rolled_back_ids.add(dep_id)

                    # FR13: attempt rollback with retries
                    _attempt_rollback(dep, reason_text, conn, cur)

                except Exception as e:
                    # Don't let one bad deployment crash the loop for others
                    log.error(
                        "Error processing deployment %d: %s",
                        dep_id, e, exc_info=True,
                    )

        except Exception as e:
            # Never let a transient error kill the detector loop
            log.error("Error in detection cycle: %s", e, exc_info=True)

        time.sleep(CHECK_INTERVAL_SEC)


if __name__ == "__main__":
    run_forever()
