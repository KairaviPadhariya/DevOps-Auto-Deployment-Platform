"""
Metrics Collector — Phase 4 (Week 6)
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
        return float(result[0]["value"][1]) if result else None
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
    If the app doesn't expose them, those fields stay 0.0.
    """
    # CPU: total cores used, excluding the POD infrastructure container
    cpu = query_prometheus(
        f'sum(rate(container_cpu_usage_seconds_total'
        f'{{namespace="{namespace}",pod=~"{app_name}.*",container!=""}}[2m]))'
    )
    # Memory: working-set bytes (what the OOM killer uses), not total RSS
    memory = query_prometheus(
        f'sum(container_memory_working_set_bytes'
        f'{{namespace="{namespace}",pod=~"{app_name}.*",container!=""}})'
    )
    # Error rate: fraction of 5xx responses (needs app /metrics endpoint)
    error_rate = query_prometheus(
        f'sum(rate(http_requests_total{{namespace="{namespace}",'
        f'pod=~"{app_name}.*",status=~"5.."}}[2m])) / '
        f'sum(rate(http_requests_total{{namespace="{namespace}",'
        f'pod=~"{app_name}.*"}}[2m]))'
    )
    # p95 latency in ms (needs app /metrics endpoint)
    latency_ms = query_prometheus(
        f'histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket'
        f'{{namespace="{namespace}",pod=~"{app_name}.*"}}[2m])) by (le)) * 1000'
    )
    return {
        "cpu_usage": cpu or 0.0,
        "memory_usage": memory or 0.0,
        "error_rate": error_rate or 0.0,
        "latency_ms": latency_ms or 0.0,
    }


def run_forever():
    conn = get_db()
    cur = conn.cursor()
    log.info(
        "Metrics collector started — PROMETHEUS_URL=%s, polling every %ds",
        PROMETHEUS_URL,
        POLL_INTERVAL_SEC,
    )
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
                if not dep["k8s_namespace"]:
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
                log.info(
                    "Recorded metrics for deployment %s (%s/%s): cpu=%.4f mem=%.0f err=%.4f lat=%.1f",
                    dep["deployment_id"], dep["k8s_namespace"], dep["app_name"],
                    m["cpu_usage"], m["memory_usage"], m["error_rate"], m["latency_ms"],
                )
        except Exception as e:
            # Never let a transient error kill the collector loop
            log.error("Error in collection cycle: %s", e, exc_info=True)

        time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    run_forever()
