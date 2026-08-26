"""
Metrics Collector — Phase 4 (Week 6)
Polls Prometheus for each live deployment's CPU, memory, error rate and
latency, and writes them into the `metrics` table (SRS FR11) so the
dashboard and the anomaly detector both have data to work from.

Run: python monitoring_service/collector.py
Requires: Prometheus scraping the cluster (see prometheus.yml).
"""
import os
import sqlite3
import time

import requests

DB_PATH = os.getenv("DB_PATH", "db/platform.db")
PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://localhost:9090")
POLL_INTERVAL_SEC = int(os.getenv("POLL_INTERVAL_SEC", "15"))


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def query_prometheus(promql: str):
    resp = requests.get(f"{PROMETHEUS_URL}/api/v1/query", params={"query": promql}, timeout=5)
    resp.raise_for_status()
    result = resp.json()["data"]["result"]
    return float(result[0]["value"][1]) if result else None


def collect_for_deployment(namespace: str, app_name: str) -> dict:
    """Runs the 4 PromQL queries for one deployment. Adjust the metric
    names here to match whatever the app/cluster actually exposes
    (cAdvisor gives cpu/memory for free; error_rate/latency need the app
    itself to expose an /metrics endpoint, or a service-mesh sidecar)."""
    cpu = query_prometheus(
        f'sum(rate(container_cpu_usage_seconds_total{{namespace="{namespace}",pod=~"{app_name}.*"}}[1m]))'
    )
    memory = query_prometheus(
        f'sum(container_memory_usage_bytes{{namespace="{namespace}",pod=~"{app_name}.*"}})'
    )
    error_rate = query_prometheus(
        f'sum(rate(http_requests_total{{namespace="{namespace}",status=~"5.."}}[1m])) '
        f'/ sum(rate(http_requests_total{{namespace="{namespace}"}}[1m]))'
    )
    latency_ms = query_prometheus(
        f'histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket'
        f'{{namespace="{namespace}"}}[1m])) by (le)) * 1000'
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
    print(f"Metrics collector started, polling every {POLL_INTERVAL_SEC}s...")
    while True:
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
            try:
                m = collect_for_deployment(dep["k8s_namespace"], dep["app_name"])
                cur.execute(
                    """INSERT INTO metrics
                       (deployment_id, cpu_usage, memory_usage, error_rate, latency_ms)
                       VALUES (?, ?, ?, ?, ?)""",
                    (dep["deployment_id"], m["cpu_usage"], m["memory_usage"],
                     m["error_rate"], m["latency_ms"]),
                )
                conn.commit()
            except requests.RequestException as e:
                print(f"Prometheus unreachable for deployment {dep['deployment_id']}: {e}")

        time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    run_forever()
