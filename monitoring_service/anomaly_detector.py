"""
Anomaly Detector — Phase 4 (Week 6) → updated Week 7
Reads the latest metrics row for each live deployment and flags + rolls
back anything that crosses a configurable threshold (SRS FR12, FR13).
This is the simple rule-based checker the README calls for before trying
Isolation Forest — swap in an ML model later without touching the rest
of the pipeline, since it only needs to change `is_anomalous()`.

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
from datetime import datetime, timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline_engine.k8s_deploy import rollback_deployment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [anomaly] %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

DB_PATH = os.getenv("DB_PATH", "db/platform.db")
CHECK_INTERVAL_SEC = int(os.getenv("CHECK_INTERVAL_SEC", "20"))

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


from datetime import datetime, timezone, timedelta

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


def run_forever():
    conn = get_db()
    cur = conn.cursor()
    cycle = 0

    log.info("Anomaly detector started, checking every %ds", CHECK_INTERVAL_SEC)
    log.info("Thresholds: %s", {k: f"{v:.4f}" for k, v in THRESHOLDS.items()})
    log.info("Metric staleness window: %ds", STALENESS_SEC)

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

                    reasons = is_anomalous(latest)
                    if not reasons:
                        log.info("  Deployment %d (%s/%s): HEALTHY — "
                                 "cpu=%.4f mem=%.0f err=%.4f lat=%.1fms",
                                 dep_id, dep["k8s_namespace"], dep["app_name"],
                                 latest["cpu_usage"], latest["memory_usage"],
                                 latest["error_rate"], latest["latency_ms"])
                        continue

                    reason_text = "; ".join(reasons)
                    log.warning(
                        "🚨 ANOMALY on deployment %d (%s/%s): %s",
                        dep_id, dep["k8s_namespace"],
                        dep["app_name"], reason_text,
                    )

                    # Mark this deployment so we don't keep retrying
                    _rolled_back_ids.add(dep_id)

                    # Attempt K8s rollback first — if it fails, we still
                    # record the event and mark the deployment so we don't
                    # keep retrying on every cycle.
                    k8s_rollback_ok = True
                    if dep["k8s_namespace"]:
                        try:
                            log.info("  Executing kubectl rollout undo for %s/%s...",
                                     dep["k8s_namespace"], dep["app_name"])
                            rollback_deployment(dep["k8s_namespace"], dep["app_name"])
                            log.info(
                                "  ✅ K8s rollback succeeded for %s/%s",
                                dep["k8s_namespace"], dep["app_name"],
                            )
                        except Exception as e:
                            log.error("  ❌ kubectl rollback failed: %s", e)
                            k8s_rollback_ok = False

                    # Record the rollback event and mark deployment as
                    # rolled back regardless — avoids infinite retries.
                    cur.execute(
                        """INSERT INTO rollback_events
                           (deployment_id, trigger_type, triggered_by, reason)
                           VALUES (?, 'anomaly_detected', 'system', ?)""",
                        (dep_id, reason_text),
                    )
                    cur.execute(
                        "UPDATE deployments SET status = 'rolled_back' WHERE id = ?",
                        (dep_id,),
                    )
                    conn.commit()
                    log.info("  📝 DB updated: deployment %d → rolled_back, "
                             "rollback_event recorded", dep_id)

                    if not k8s_rollback_ok:
                        log.warning(
                            "  Deployment %d marked rolled_back in DB but K8s "
                            "rollback failed — manual intervention may be needed",
                            dep_id,
                        )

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
