# Predictive Auto Deployment Platform — Starter Scaffold

This project includes a webhook receiver, pipeline engine, ML risk service,
and a Streamlit dashboard for pipeline, deployment, risk, and rollback history.

## Prerequisites
- Python 3.11+
- Docker Desktop (with Docker Compose)
- Minikube or k3s (for Phase 2 onward — not required to run Phase 1)
- A GitHub repo with a Dockerfile, to test against

## 1. Set up the database
```bash
cd db
sqlite3 platform.db < schema.sql
cd ..
```

## 2. Run services locally (without Docker, for fast iteration)
```bash
# Terminal 1 — ML service
cd ml_service
pip install -r requirements.txt
python train_model.py        # trains on synthetic data, produces model.joblib
uvicorn app:app --reload --port 8002

# Terminal 2 — Webhook service
cd webhook_service
pip install -r requirements.txt
export GITHUB_WEBHOOK_SECRET=your_secret_here
export DB_PATH=../db/platform.db
uvicorn app:app --reload --port 8001
```

## 3. Or run with Docker Compose
```bash
export GITHUB_WEBHOOK_SECRET=your_secret_here
docker compose up --build
```

## 4. Connect a repository
```bash
curl -X POST "http://localhost:8001/repositories/connect?github_url=https://github.com/you/your-repo"
```
This returns a `webhook_secret` — use it to register a GitHub webhook
pointing at `http://<your-host>:8001/webhook/github`, content type
`application/json`, secret = the value returned, events = "push".

## 5. Test the ML endpoint directly
```bash
curl -X POST http://localhost:8002/predict-risk \
  -H "Content-Type: application/json" \
  -d '{"lines_added": 120, "lines_deleted": 40, "files_changed": 5,
       "build_time_sec": 45, "test_pass_rate": 0.9, "commit_message_length": 30}'
```

## 6. Open the dashboard
The dashboard reads `db/platform.db` in read-only mode and refreshes its data
every 15 seconds. Start it from the project root:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```
Open the local URL printed by Streamlit (usually `http://localhost:8501`).
Use the repository selector in the sidebar to filter pipeline runs,
deployments, rollback history, and the risk-score chart. To use another
SQLite database, set `DB_PATH` before starting Streamlit.

## 7. Open Grafana project dashboards
Start the Minikube monitoring resources and Grafana from the project root:
```bash
kubectl apply -f k8s_manifests/monitoring/
docker compose up -d grafana
```
Open `http://localhost:3000` and sign in with `admin` / `admin` (change the
password for non-demo use). Grafana provisions the Prometheus datasource and
the **Predictive Auto-Deploy** dashboard automatically. The dashboard has a
`namespace` selector and panels for container CPU, memory working set, HTTP
request rate, 5xx error ratio, p95 latency, and target availability (`up`).
Open the dashboard directly at
`http://localhost:3000/d/predictive-auto-deploy-overview/predictive-auto-deploy`.

The datasource uses `http://host.docker.internal:30090`, which reaches the
Prometheus NodePort on the Minikube host from Grafana in Docker Desktop. On a
Docker host that does not provide `host.docker.internal`, forward Prometheus
on the host:
```bash
kubectl port-forward -n monitoring svc/prometheus 19090:9090
```
Then change `url` in
`grafana/provisioning/datasources/prometheus.yml` to
`http://host.docker.internal:19090` and restart Grafana with
`docker compose restart grafana`. Keep the port-forward running while using
Grafana.

## What's next (in build order)
1. **Phase 2**: Wire `pipeline_engine/pipeline.py`'s `_deploy()` to real
   `kubectl` commands against Minikube/k3s, one namespace per repo.
2. **Phase 3**: Replace `generate_synthetic_data()` in `train_model.py`
   with real historical data once pipeline_runs accumulates, or seed
   with the TravisTorrent dataset.
3. **Phase 4**: Add a Prometheus exporter to deployed apps, set up
   Grafana, and add a simple threshold-rule anomaly checker before
   trying Isolation Forest.
4. **Phase 5**: Connect risk score + anomaly signal to an automatic
   rollback call, plus a manual override endpoint.
5. **Phase 6**: The Streamlit dashboard queries SQLite directly and shows
   pipeline runs, deployments, rollback history, and risk-score trends.

## Project structure
```
predictive-auto-deploy/
├── webhook_service/   # GitHub webhook receiver (Phase 1)
├── pipeline_engine/    # build/test/deploy orchestration (Phase 1-2)
├── ml_service/         # risk prediction API (Phase 3)
├── db/                 # schema.sql, platform.db
├── dashboard/          # Streamlit project dashboard
├── docker-compose.yml
└── README.md
```
