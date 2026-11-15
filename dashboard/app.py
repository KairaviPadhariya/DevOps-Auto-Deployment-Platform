"""Streamlit UI for the predictive auto-deploy webhook API."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import time
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.getenv("DB_PATH", str(ROOT / "db" / "platform.db")))
API_BASE = os.getenv("WEBHOOK_API_URL", "http://localhost:8001").rstrip("/")
REQUEST_TIMEOUT = (1.5, 2.5)
THRESHOLDS = {
    "cpu_usage": float(os.getenv("THRESHOLD_CPU_USAGE", "0.9")),
    "memory_usage": float(os.getenv("THRESHOLD_MEMORY_USAGE", str(250 * 1024 * 1024))),
    "error_rate": float(os.getenv("THRESHOLD_ERROR_RATE", "0.05")),
    "latency_ms": float(os.getenv("THRESHOLD_LATENCY_MS", "1000")),
}

st.set_page_config(page_title="Deploy Dashboard", page_icon="🚀", layout="wide")


def api_get(path: str, *, params: dict | None = None) -> dict:
    response = requests.get(f"{API_BASE}{path}", params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def api_post(path: str, *, params: dict | None = None, headers: dict | None = None) -> dict:
    response = requests.post(
        f"{API_BASE}{path}", params=params, headers=headers, timeout=(2, 180)
    )
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=3.5, show_spinner=False)
def repositories() -> list[dict]:
    return api_get("/repositories").get("repositories", [])


@st.cache_data(ttl=3.5, show_spinner=False)
def runs(repo_id: int) -> list[dict]:
    return api_get(f"/repositories/{repo_id}/runs").get("runs", [])


@st.cache_data(ttl=3.5, show_spinner=False)
def rollback_rows() -> list[dict]:
    return api_get("/rollbacks").get("rollbacks", [])


@st.cache_data(ttl=3.5, show_spinner=False)
def metric_rows(deployment_id: int) -> list[dict]:
    return api_get(f"/deployments/{deployment_id}/metrics", params={"limit": 500}).get("metrics", [])


@st.cache_data(ttl=5, show_spinner=False)
def deployment_rows() -> list[dict]:
    """Read deployments read-only: webhook API has no deployment-list endpoint."""
    if not DB_PATH.exists():
        return []
    uri = f"file:{DB_PATH.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=1) as conn:
        conn.row_factory = sqlite3.Row
        columns = {row[1] for row in conn.execute("PRAGMA table_info(deployments)")}
        if not columns:
            return []
        access = "d.access_url" if "access_url" in columns else "NULL AS access_url"
        query = f"""SELECT d.id, d.pipeline_run_id, d.status, d.deployed_at, d.image_tag,
                          d.environment, {access}, r.id AS repository_id,
                          r.name AS repository_name, pr.commit_sha
                   FROM deployments d JOIN pipeline_runs pr ON pr.id=d.pipeline_run_id
                   JOIN repositories r ON r.id=pr.repository_id
                   ORDER BY d.deployed_at DESC, d.id DESC"""
        return [dict(row) for row in conn.execute(query).fetchall()]


def prometheus_url() -> str:
    configured = os.getenv("PROMETHEUS_DASHBOARD_URL")
    if configured:
        return configured
    try:
        ip = subprocess.run(["minikube", "ip"], capture_output=True, text=True,
                            timeout=1, check=True).stdout.strip()
        if ip:
            return f"http://{ip}:30090"
    except (OSError, subprocess.SubprocessError):
        pass
    return "http://localhost:9090"


def short_sha(value) -> str:
    return str(value or "")[:8]


def timeline(run: dict) -> None:
    status = str(run.get("build_status") or "pending").lower()
    test_rate = run.get("test_pass_rate")
    risk = run.get("risk_score")
    deploy_status = run.get("deployment_status")
    if status == "pending":
        active, complete = 0, -1
    elif status == "running":
        active = 3 if risk is not None else (2 if test_rate is not None else 1)
        complete = active - 1
    elif status in {"passed", "failed"}:
        complete = 4 if deploy_status else (3 if risk is not None else (2 if test_rate is not None else 1))
        active = -1
    else:
        complete, active = -1, 0
    labels = ["Cloning", "Building", "Testing", "Scoring", "Deploying"]
    cols = st.columns(5)
    for index, (column, label) in enumerate(zip(cols, labels)):
        if index <= complete:
            text, icon = "Complete", "✅"
        elif index == active:
            text, icon = "In progress", "🔄"
        elif status == "failed" and index == complete + 1:
            text, icon = "Failed / stopped", "❌"
        else:
            text, icon = "Waiting", "⏳"
        column.markdown(f"**{icon} {label}**")
        column.caption(text)
    if status == "running":
        st.caption("The API exposes overall run status and completed outputs, but not the exact current pipeline substage.")


def contribution_data(raw) -> pd.DataFrame:
    """Extract contributions ONLY from risk_explanation['contributions']."""
    try:
        obj = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        obj = {}
    if not isinstance(obj, dict):
        return pd.DataFrame(columns=["Feature", "Contribution"])
    # Only read from the 'contributions' sub-key (FR15)
    contribs = obj.get("contributions", {})
    if not isinstance(contribs, dict):
        return pd.DataFrame(columns=["Feature", "Contribution"])
    vals = []
    for key, value in contribs.items():
        try:
            number = float(value)
        except (ValueError, TypeError):
            continue
        vals.append((str(key), number))
    return pd.DataFrame(vals, columns=["Feature", "Contribution"]).sort_values(
        "Contribution", key=lambda col: col.abs(), ascending=False
    ) if vals else pd.DataFrame(columns=["Feature", "Contribution"])


def render_metrics(dep_id: int) -> None:
    try:
        rows = metric_rows(dep_id)
    except requests.RequestException as exc:
        st.error(f"Could not load metrics from webhook service: {exc}")
        return
    if not rows:
        st.info("No metric samples are available for this deployment yet.")
        return
    frame = pd.DataFrame(rows)
    frame["recorded_at"] = pd.to_datetime(frame["recorded_at"], errors="coerce")
    frame = frame.dropna(subset=["recorded_at"]).sort_values("recorded_at")
    for field, title, unit in [
        ("cpu_usage", "CPU", "cores"),
        ("memory_usage", "Memory", "bytes"),
        ("error_rate", "Error rate", "fraction"),
        ("latency_ms", "Latency", "ms"),
    ]:
        chart = alt.Chart(frame).mark_line(point=True).encode(
            x=alt.X("recorded_at:T", title="Time"),
            y=alt.Y(f"{field}:Q", title=f"{title} ({unit})"),
            tooltip=["recorded_at:T", alt.Tooltip(f"{field}:Q", title=title)],
        )
        chart = chart + alt.Chart(pd.DataFrame({"threshold": [THRESHOLDS[field]]})).mark_rule(
            color="red", strokeDash=[6, 4]
        ).encode(y="threshold:Q")
        st.altair_chart(chart.properties(height=220), use_container_width=True)


st.title("🚀 Predictive Auto-Deploy")
st.caption("Connect repositories, deploy commits, and follow risk and runtime health.")
start_time = time.perf_counter()

with st.sidebar:
    st.header("Connected repositories")
    st.link_button("Prometheus", prometheus_url(), use_container_width=True)
    st.link_button("Grafana", "http://localhost:3000", use_container_width=True)
    st.caption(f"Webhook API: {API_BASE}")
    try:
        repo_list = repositories()
        repo_error = None
    except requests.RequestException as exc:
        repo_list, repo_error = [], str(exc)
    if repo_list:
        repo_map = {f"{row['name']} (#{row['id']})": row for row in repo_list}
        picked_label = st.selectbox("Repository", list(repo_map))
        selected_repo = repo_map[picked_label]
    else:
        selected_repo = None
        if repo_error:
            st.warning(f"Webhook service unavailable: {repo_error}")

connect_tab, deploy_tab, metrics_tab, history_tab = st.tabs(
    ["Connect repository", "Runs & risk", "Live metrics", "Deployments & rollbacks"]
)

with connect_tab:
    st.subheader("Connect repository")
    with st.form("connect_repo", clear_on_submit=False):
        github_url = st.text_input(
            "GitHub repository URL",
            placeholder="https://github.com/owner/repo",
            autocomplete="url",
        )
        submitted = st.form_submit_button("Connect", type="primary")
    if submitted:
        if not github_url.strip():
            st.error("Enter a GitHub repository URL.")
        else:
            try:
                result = api_post("/repositories/connect", params={"github_url": github_url.strip()})
                st.session_state["connect_notice"] = ("success", f"Connected {result.get('repository_name', github_url)}. "
                    f"Webhook registered: {'yes' if result.get('webhook_registered') else 'no'}.")
                repositories.clear()
                st.rerun()
            except requests.HTTPError as exc:
                detail = exc.response.text if exc.response is not None else str(exc)
                st.error(f"Could not connect repository: {detail}")
            except requests.RequestException as exc:
                st.error(f"Could not reach webhook service at {API_BASE}: {exc}")
    notice = st.session_state.pop("connect_notice", None)
    if notice:
        getattr(st, notice[0])(notice[1])

with deploy_tab:
    st.subheader("Pipeline runs and risk")
    if selected_repo is None:
        st.info("Connect a repository or make the webhook service available to see runs.")
    else:
        repo_id = int(selected_repo["id"])
        if st.button("Deploy latest commit", type="primary", key="deploy_latest"):
            try:
                result = api_post(f"/repositories/{repo_id}/deploy")
                st.session_state["focus_run_id"] = result.get("pipeline_run_id")
                st.session_state["pending_run_selection"] = result.get("pipeline_run_id")
                runs.clear()
                st.rerun()
            except requests.RequestException as exc:
                st.error(f"Deploy request failed: {exc}")

        @st.fragment(run_every="5s")
        def live_runs():
            try:
                run_list = runs(repo_id)
            except requests.RequestException as exc:
                st.error(f"Could not load runs: {exc}")
                return
            if not run_list:
                st.info("No pipeline runs for this repository yet.")
                return
            focus = st.session_state.get("focus_run_id")
            labels = {
                f"Run #{r['id']} · {short_sha(r.get('commit_sha'))} · {r.get('build_status') or 'unknown'}"
                + (" · selected" if r.get("id") == focus else ""): r for r in run_list
            }
            pending_run_id = st.session_state.get("pending_run_selection")
            if pending_run_id is not None:
                pending_label = next(
                    (label for label, item in labels.items() if item.get("id") == pending_run_id),
                    None,
                )
                if pending_label is not None:
                    st.session_state[f"run_choice_{repo_id}"] = pending_label
                    st.session_state.pop("pending_run_selection", None)
            selected_label = st.selectbox("Run", list(labels), key=f"run_choice_{repo_id}")
            run = labels[selected_label]
            if str(run.get("build_status", "")).lower() in {"pending", "running"}:
                st.caption("This page checks for updates every 5 seconds while the run is active.")
            timeline(run)
            risk = run.get("risk_score")
            if risk is not None:
                # Use the stored threshold from risk_explanation, not hard-coded 0.7
                threshold = 0.7
                risk_expl = run.get("risk_explanation")
                if risk_expl:
                    try:
                        expl_obj = json.loads(risk_expl) if isinstance(risk_expl, str) else risk_expl
                        if isinstance(expl_obj, dict) and "threshold" in expl_obj:
                            threshold = float(expl_obj["threshold"])
                    except (ValueError, TypeError):
                        pass
                stored_risk_level = run.get("risk_level")
                likely_pass = float(risk) < threshold
                if stored_risk_level:
                    label = f"{stored_risk_level.upper()} RISK"
                else:
                    label = "LIKELY TO PASS" if likely_pass else "LIKELY TO FAIL"
                verdict_text = f"PASS · {label}" if likely_pass else f"FAIL · {label}"
                st.markdown(
                    f"<div style='padding:14px;border-radius:10px;background:{'#167d45' if likely_pass else '#a32929'};"
                    f"color:white;font-size:26px;font-weight:700;text-align:center'>"
                    f"{verdict_text}</div>",
                    unsafe_allow_html=True,
                )
                st.progress(max(0.0, min(1.0, float(risk))), text=f"Risk score: {float(risk):.3f} (threshold {threshold:.3f})")
            else:
                st.info("Risk score will appear after pipeline scoring completes.")
            left, right = st.columns(2)
            left.metric("Build status", run.get("build_status") or "Unknown")
            dep_display = run.get("deployment_status") or ("Blocked" if run.get("blocked") else "Not deployed")
            if dep_display == "blocked":
                dep_display = "Blocked"
            right.metric("Deployment", dep_display)
            contributions = contribution_data(run.get("risk_explanation"))
            if not contributions.empty:
                st.markdown("**Feature contributions**")
                st.bar_chart(contributions.set_index("Feature"), horizontal=True)
            elif risk is not None:
                st.caption("No numeric feature contributions were returned for this run.")
            if run.get("deployed") and run.get("access_url"):
                st.link_button("Open running app", run["access_url"], type="primary")
            elif run.get("blocked") or not run.get("deployed"):
                reason = run.get("deployment_reason") or run.get("deployment_status") or "Deployment has not completed."
                st.warning(f"Not deployed: {reason}")
        live_runs()

with metrics_tab:
    st.subheader("Live deployment metrics")
    try:
        deps = deployment_rows()
    except (sqlite3.Error, OSError) as exc:
        deps = []
        st.error(f"Could not read deployment history from {DB_PATH}: {exc}")
    if selected_repo:
        deps = [d for d in deps if d["repository_id"] == selected_repo["id"]]
    if deps:
        dep_options = {
            f"#{d['id']} · {d.get('repository_name')} · {d.get('status')} · {short_sha(d.get('commit_sha'))}": d
            for d in deps
        }
        chosen = st.selectbox("Deployment", list(dep_options))
        deployment = dep_options[chosen]
        render_metrics(int(deployment["id"]))
    else:
        st.info("No deployments are available for the selected repository.")

with history_tab:
    st.subheader("Deployments")
    try:
        deps = deployment_rows()
    except (sqlite3.Error, OSError) as exc:
        deps = []
        st.error(f"Could not read deployments: {exc}")
    if selected_repo:
        deps = [d for d in deps if d["repository_id"] == selected_repo["id"]]
    if deps:
        table = pd.DataFrame(deps)
        table["commit_sha"] = table["commit_sha"].map(short_sha)
        table = table.rename(columns={"repository_name": "repository", "commit_sha": "commit"})
        st.dataframe(table[["id", "repository", "commit", "status", "image_tag", "environment", "deployed_at", "access_url"]],
                     use_container_width=True, hide_index=True, column_config={"access_url": st.column_config.LinkColumn("Running app")})
        candidates = [d for d in deps if d.get("status") in {"live", "rolled_back"}]
        if candidates:
            by_label = {f"Deployment #{d['id']} · {d.get('status')} · {d.get('image_tag') or short_sha(d.get('commit_sha'))}": d for d in candidates}
            target_label = st.selectbox("Version to restore", list(by_label))
            if st.button("Rollback to this version", type="secondary"):
                secret = os.getenv("ADMIN_SECRET")
                if not secret:
                    st.error("Set ADMIN_SECRET in the dashboard environment before requesting a rollback.")
                else:
                    try:
                        result = api_post(f"/deployments/{by_label[target_label]['id']}/rollback",
                                          params={"reason": "Requested from dashboard"},
                                          headers={"X-Admin-Secret": secret})
                        st.success(f"Rollback request completed: {result.get('status', 'success')}.")
                        rollback_rows.clear()
                        deployment_rows.clear()
                        st.rerun()
                    except requests.HTTPError as exc:
                        st.error(f"Rollback failed: {exc.response.text if exc.response is not None else exc}")
                    except requests.RequestException as exc:
                        st.error(f"Rollback request failed: {exc}")
    else:
        st.info("No deployment history is available.")
    st.subheader("Rollback history")
    try:
        rollbacks = rollback_rows()
        if selected_repo:
            rollbacks = [r for r in rollbacks if r.get("repository_id") == selected_repo["id"]]
        if rollbacks:
            st.dataframe(pd.DataFrame(rollbacks), use_container_width=True, hide_index=True)
        else:
            st.info("No rollback events for the selected repository.")
    except requests.RequestException as exc:
        st.error(f"Could not load rollback history from webhook service: {exc}")

elapsed = time.perf_counter() - start_time
st.caption(f"Dashboard data loaded in {elapsed:.2f}s · loading target < 3s")
