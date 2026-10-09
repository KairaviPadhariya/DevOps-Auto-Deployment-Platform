"""
Anomaly Detector — Phase 4 (Week 6), threshold-rule version
Reads the latest metrics row for each live deployment and flags + rolls
back anything that crosses a fixed threshold (SRS FR12, FR13). This is
the simple rule-based checker the README calls for before trying
Isolation Forest — swap in an ML model later without touching the rest
of the pipeline, since it only needs to change `is_anomalous()`.

Run: python monitoring_service/anomaly_detector.py

Requires:
  - collector.py to be writing rows into the `metrics` table.
  - kubectl on PATH, pointing at the Minikube cluster.
"""
import logging
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline_engine.k8s_deploy import rollback_deployment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [anomaly] %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

DB_PATH = os.getenv("DB_PATH", "db/platform.db")
CHECK_INTERVAL_SEC = int(os.getenv("CHECK_INTERVAL_SEC", "20"))

# Starting thresholds — placeholders until real traffic data lets us
# tune these properly. NFR: rollback should happen within ~30s of an
# anomaly being detected, so keep CHECK_INTERVAL_SEC well under that.
THRESHOLDS = {
    "cpu_usage": 0.9,                    # cores
    "memory_usage": 250 * 1024 * 1024,   # bytes
    "error_rate": 0.05,                  # 5% of requests failing
    "latency_ms": 1000,                  # 1s p95
}


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def is_anomalous(metric_row) -> list[str]:
    reasons = []
    for field, limit in THRESHOLDS.items():
        value = metric_row[field]
        if value is not None and value > limit:
            reasons.append(f"{field}={value:.3f} > {limit}")
    return reasons


def run_forever():
    conn = get_db()
    cur = conn.cursor()
    log.info("Anomaly detector started, checking every %ds...", CHECK_INTERVAL_SEC)
    while True:
        try:
            live_deployments = cur.execute(
                """SELECT d.id as deployment_id, r.k8s_namespace, r.name as app_name
                   FROM deployments d
                   JOIN pipeline_runs pr ON d.pipeline_run_id = pr.id
                   JOIN repositories r ON pr.repository_id = r.id
                   WHERE d.status = 'live'"""
            ).fetchall()

            for dep in live_deployments:
                try:
                    latest = cur.execute(
                        """SELECT * FROM metrics WHERE deployment_id = ?
                           ORDER BY recorded_at DESC LIMIT 1""",
                        (dep["deployment_id"],),
                    ).fetchone()
                    if latest is None:
                        continue

                    reasons = is_anomalous(latest)
                    if not reasons:
                        continue

                    reason_text = "; ".join(reasons)
                    log.warning(
                        "Anomaly on deployment %s (%s/%s): %s",
                        dep["deployment_id"], dep["k8s_namespace"],
                        dep["app_name"], reason_text,
                    )

                    # Attempt K8s rollback first — if it fails, we still
                    # record the event and mark the deployment so we don't
                    # keep retrying on every cycle.
                    k8s_rollback_ok = True
                    if dep["k8s_namespace"]:
                        try:
                            rollback_deployment(dep["k8s_namespace"], dep["app_name"])
                            log.info(
                                "K8s rollback succeeded for %s/%s",
                                dep["k8s_namespace"], dep["app_name"],
                            )
                        except Exception as e:
                            log.error("kubectl rollback failed: %s", e)
                            k8s_rollback_ok = False

                    # Record the rollback event and mark deployment as
                    # rolled back regardless — avoids infinite retries.
                    cur.execute(
                        """INSERT INTO rollback_events
                           (deployment_id, trigger_type, triggered_by, reason)
                           VALUES (?, 'anomaly_detected', 'system', ?)""",
                        (dep["deployment_id"], reason_text),
                    )
                    cur.execute(
                        "UPDATE deployments SET status = 'rolled_back' WHERE id = ?",
                        (dep["deployment_id"],),
                    )
                    conn.commit()

                    if not k8s_rollback_ok:
                        log.warning(
                            "Deployment %s marked rolled_back in DB but K8s "
                            "rollback failed — manual intervention may be needed",
                            dep["deployment_id"],
                        )

                except Exception as e:
                    # Don't let one bad deployment crash the loop for others
                    log.error(
                        "Error processing deployment %s: %s",
                        dep["deployment_id"], e, exc_info=True,
                    )

        except Exception as e:
            # Never let a transient error kill the detector loop
            log.error("Error in detection cycle: %s", e, exc_info=True)

        time.sleep(CHECK_INTERVAL_SEC)


if __name__ == "__main__":
    run_forever()
