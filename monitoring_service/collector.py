"""
Metrics Collector — Phase 4 (Week 6) → updated Week 7
Polls Prometheus for each live deployment's CPU, memory, error rate and
latency, and writes them into the `metrics` table (SRS FR11) so the
dashboard and the anomaly detector both have data to work from.

Run: python monitoring_service/collector.py

Requires:
  - Prometheus running inside Minikube (see k8s_manifests/monitoring/).
  - Set PROMETHEUS_URL to the Minikube NodePort URL:
      export PROMETHEUS_URL=$(minikube service prometheus -n monitoring --url)
    The default http://localhost:9090 only works if you have a port-forward
    or are running this script inside the cluster.
"""
import logging
import os
import sqlite3
import time

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [collector] %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

DB_PATH = os.getenv("DB_PATH", "db/platform.db")
PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://localhost:9090")
POLL_INTERVAL_SEC = int(os.getenv("POLL_INTERVAL_SEC", "15"))


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def query_prometheus(promql: str):
    """Execute a PromQL instant query. Returns the scalar value of the
    first result, or None if the query returned no data or Prometheus
    was unreachable."""
    try:
        resp = requests.get(
            f"{PROMETHEUS_URL}/api/v1/query",
            params={"query": promql},
            timeout=5,
        )
        resp.raise_for_status()
        result = resp.json()["data"]["result"]
        if not result:
            return None
        val = float(result[0]["value"][1])
        # NaN from Prometheus (e.g. division by zero in PromQL) → None
        if val != val:  # NaN check
            return None
        return val
    except requests.RequestException as e:
        log.warning("Prometheus request failed: %s", e)
        return None
    except (KeyError, IndexError, ValueError, TypeError) as e:
        log.warning("Unexpected Prometheus response shape: %s", e)
        return None


def collect_for_deployment(namespace: str, app_name: str) -> dict:
    """Runs the 4 PromQL queries for one deployment.

    CPU / memory come from cAdvisor (always available on any K8s node).
    error_rate and latency require the app to expose Prometheus-format
    metrics (http_requests_total, http_request_duration_seconds_bucket).
    If the app doesn't expose them, those fields stay None (stored as NULL).

    NOTE: Demo apps must expose http_requests_total and
    http_request_duration_seconds for error_rate and latency to be collected.
    """
    # CPU: total cores used, scoped by namespace
    cpu = query_prometheus(
        f'sum(rate(container_cpu_usage_seconds_total'
        f'{{namespace="{namespace}",pod=~"(?i){app_name}.*"}}[2m]))'
    )
    # Memory: working-set bytes (what the OOM killer uses), scoped by namespace
    memory = query_prometheus(
        f'sum(container_memory_working_set_bytes'
        f'{{namespace="{namespace}",pod=~"(?i){app_name}.*"}})'
    )
    # Error rate: fraction of 5xx responses, scoped by namespace
    error_query = (
        '('
        'sum(rate(http_requests_total{'
        f'namespace="{namespace}",status=~"5.."'
        '}[2m])) or vector(0)'
        ') / clamp_min('
        f'sum(rate(http_requests_total{{namespace="{namespace}"}}[2m]))'
        ', 1e-9)'
    )
    # p95 latency in ms, scoped by namespace
    latency_query = (
        'histogram_quantile(0.95, '
        f'sum(rate(http_request_duration_seconds_bucket{{namespace="{namespace}"}}[2m])) by (le)) '
        '* 1000'
    )

    # Execute the queries to obtain numeric metric values
    error_rate = query_prometheus(error_query)
    latency_ms = query_prometheus(latency_query)

    # Log which metrics were actually found versus missing
    found = []
    missing = []

    for name, val in [
        ("cpu", cpu),
        ("memory", memory),
        ("error_rate", error_rate),
        ("latency_ms", latency_ms),
    ]:
        if val is not None:
            found.append(name)
        else:
            missing.append(name)

    if missing:
        log.info(
            "  [%s/%s] metrics found: %s | missing (stored as NULL): %s",
            namespace, app_name, found, missing,
        )
        if "error_rate" in missing and "latency_ms" in missing:
            log.info(
                "  [%s/%s] App may not expose /metrics endpoint. "
                "Demo apps must expose http_requests_total and "
                "http_request_duration_seconds for these metrics.",
                namespace, app_name,
            )

    return {
        "cpu_usage": cpu,
        "memory_usage": memory,
        "error_rate": error_rate,
        "latency_ms": latency_ms,
    }


def run_forever():
    conn = get_db()
    cur = conn.cursor()
    cycle = 0
    log.info(
        "Metrics collector started — PROMETHEUS_URL=%s, polling every %ds",
        PROMETHEUS_URL,
        POLL_INTERVAL_SEC,
    )

    # Quick connectivity check
    try:
        resp = requests.get(f"{PROMETHEUS_URL}/-/ready", timeout=3)
        if resp.status_code == 200:
            log.info("Prometheus is reachable and ready")
        else:
            log.warning("Prometheus returned status %d on readiness check", resp.status_code)
    except requests.RequestException as e:
        log.warning("Cannot reach Prometheus at %s: %s", PROMETHEUS_URL, e)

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

            log.info("--- Cycle %d: found %d live deployment(s) ---",
                     cycle, len(live_deployments))

            collected = 0
            for dep in live_deployments:
                if not dep["k8s_namespace"]:
                    log.info("  Skipping deployment %s: no k8s_namespace set",
                             dep["deployment_id"])
                    continue
                m = collect_for_deployment(dep["k8s_namespace"], dep["app_name"])
                cur.execute(
                    """INSERT INTO metrics
                       (deployment_id, cpu_usage, memory_usage, error_rate, latency_ms)
                       VALUES (?, ?, ?, ?, ?)""",
                    (dep["deployment_id"], m["cpu_usage"], m["memory_usage"],
                     m["error_rate"], m["latency_ms"]),
                )
                conn.commit()
                collected += 1
                log.info(
                    "  Recorded metrics for deployment %s (%s/%s): "
                    "cpu=%s mem=%s err=%s lat=%sms",
                    dep["deployment_id"],
                    dep["k8s_namespace"],
                    dep["app_name"],
                    f"{m['cpu_usage']:.4f}" if m["cpu_usage"] is not None else "N/A",
                    f"{m['memory_usage']:.0f}" if m["memory_usage"] is not None else "N/A",
                    f"{m['error_rate']:.4f}" if m["error_rate"] is not None else "N/A",
                    f"{m['latency_ms']:.1f}" if m["latency_ms"] is not None else "N/A",
                )

            if collected == 0 and len(live_deployments) > 0:
                log.info("  No deployments had valid k8s_namespace, nothing collected")
            elif len(live_deployments) == 0:
                log.info("  No live deployments in DB, waiting...")

        except Exception as e:
            # Never let a transient error kill the collector loop
            log.error("Error in collection cycle: %s", e, exc_info=True)

        time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    run_forever()
