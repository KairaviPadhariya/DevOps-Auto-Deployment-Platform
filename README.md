# Predictive Auto Deployment Platform

This project includes a webhook receiver, pipeline engine, ML risk service,
and a Streamlit dashboard for pipeline, deployment, risk, and rollback history.
Push-triggered failure-risk predictions are stored on pipeline runs and can gate
deployment; GitHub `workflow_run` predictions are also available for outcome
tracking.

## Prerequisites
- Python 3.11+
- Docker Desktop (with Docker Compose)
- Minikube or k3s (for Phase 2 onward — not required to run Phase 1)
- A GitHub repo with a Dockerfile, to test against

## 1. Set up the database
```powershell
sqlite3 db/platform.db ".read db/schema.sql"
```

## 2. Run services locally (PowerShell)
Open two PowerShell terminals from the repository root.

Terminal 1 — ML service (install dependencies once; do not retrain for serving):
```powershell
cd ml_service
py -m pip install -r requirements.txt
uvicorn app:app --reload --port 8002
```

Terminal 2 — webhook service:
```powershell
cd webhook_service
py -m pip install -r requirements.txt
$env:GITHUB_WEBHOOK_SECRET = "your_secret_here"
$env:DB_PATH = "../db/platform.db"
uvicorn app:app --reload --port 8001
```
Existing database files get the prediction table created
when the first workflow-run event arrives.

## 3. Or run with Docker Compose
```powershell
$env:GITHUB_WEBHOOK_SECRET = "your_secret_here"
docker compose up --build
```

## 4. Connect a repository
```bash
curl -X POST "http://localhost:8001/repositories/connect?github_url=https://github.com/you/your-repo"
```
This returns a `webhook_secret` — use it to register a GitHub webhook
pointing at `http://<your-host>:8001/webhook/github`, content type
`application/json`, secret = the value returned, and subscribe to both `push`
and `workflow_run` events. `workflow_run` predictions are attempted at
`requested`; because GitHub does not emit `requested` for reruns, `in_progress`
is used as a pre-completion fallback and recorded as such.

## 5. Prediction API and dashboard
`POST http://localhost:8002/predict-risk` expects `{"features": { ... }}` with
the model's verified pre-run feature schema. Missing numeric Git features may be
`null` and flow through the saved pipeline's median imputer; `event` is required.
The threshold is `FAILURE_CLASSIFICATION_THRESHOLD` (default `0.5`, the existing
validation-reported threshold). The push pipeline uses that model threshold as a
deployment gate after build and tests pass: predictions at or above it block the
deployment, and scores are written to `pipeline_runs.risk_score` and
`pipeline_runs.risk_explanation`. If the ML service is unavailable or returns an
invalid response, the gate fails closed and the pipeline is marked failed. Risk
bands default to low below `0.30`, medium from `0.30` to below `0.60`, and high
from `0.60`; configure with `LOW_RISK_MAX` and `MEDIUM_RISK_MAX`.

The webhook service exposes `GET /predictions` (JSON) and
`GET /predictions/dashboard` (HTML). The table shows probability, risk, timestamp,
model version, and actual workflow conclusion in separate columns.

## 6. Tests
From the repository root, install both services' requirements and run:
```powershell
py -m pip install -r ml_service/requirements.txt
py -m pip install -r webhook_service/requirements.txt
py -m pip install pytest httpx
py -m pytest tests -v
```

## 6. Open the dashboard
Run the dashboard and its API/ML dependencies in Docker, so their Python
packages stay isolated from your normal system Python:
```bash
docker compose up --build -d webhook-service ml-service dashboard
```
Open `http://localhost:8501`. The dashboard reads `db/platform.db` in
read-only mode and uses the repository selector in the sidebar to filter runs,
deployments, rollback history, and the risk-score chart. To use another
SQLite database, update the dashboard service's `DB_PATH` in Compose.

For real Kubernetes deployments and rollbacks initiated from the dashboard,
run the webhook API on the host so it can use the host's `kubectl` and Minikube
credentials. The API container does not include those host tools or credentials.
Keep the dashboard and ML service in Compose, but stop the webhook container:

```bash
docker compose stop webhook-service
```

In a terminal from the repository root, install the API requirements and run
the webhook API with the same `ADMIN_SECRET` used by the dashboard:

```bash
python3 -m pip install -r webhook_service/requirements.txt
export ADMIN_SECRET='your-admin-secret'
export GITHUB_WEBHOOK_SECRET='your-webhook-secret'
export DB_PATH="$PWD/db/platform.db"
export ML_SERVICE_URL=http://localhost:8002
export DEMO_MODE=false
python3 -m uvicorn webhook_service.app:app --host 0.0.0.0 --port 8001
```

In a second terminal, point the containerized dashboard to the host API and
recreate only the dashboard container:

```bash
export ADMIN_SECRET='your-admin-secret'
export WEBHOOK_API_URL=http://host.docker.internal:8001
docker compose up -d --no-deps dashboard
```

Keep the host API running while using the dashboard. Rollbacks appear under
**Deployments & rollbacks → Rollback history** after Kubernetes confirms the
requested image rollout is healthy. For a database-only demonstration without
changing Kubernetes, set `DEMO_MODE=true` on the webhook API; this records a
simulated rollback and must not be mistaken for a real cluster rollback.

## 7. Open Grafana project dashboards
Start Minikube's monitoring resources from the project root:
```bash
minikube start
kubectl apply -f k8s_manifests/monitoring/
```
In a separate terminal, keep Prometheus port-forwarding active:
```bash
kubectl port-forward -n monitoring svc/prometheus 19090:9090
```
Start the API, ML service, Streamlit dashboard, and Grafana in another terminal:
```bash
docker compose up --build -d webhook-service ml-service dashboard grafana
```
If you have a locally started webhook server holding port 8001, stop it before
starting the Compose services. Find its PID with `lsof -nP -iTCP:8001 -sTCP:LISTEN`
and stop that process with `kill <PID>`.
This runs each Python component with its own container dependencies, avoiding
conflicts between the FastAPI and Streamlit dependency versions. The dashboard
reads the shared SQLite DB read-only and reaches the API over the Compose network.

Open `http://localhost:3000` and sign in with `admin` / `admin` (change the
password for non-demo use). Grafana provisions the Prometheus datasource and
the **Predictive Auto-Deploy** dashboard automatically. The dashboard has a
`namespace` selector and panels for container CPU, memory working set, HTTP
request rate, 5xx error ratio, p95 latency, and target availability (`up`).
Open the dashboard directly at
`http://localhost:3000/d/predictive-auto-deploy-overview/predictive-auto-deploy`.

Grafana's provisioned datasource uses `http://host.docker.internal:19090` to
reach that port-forward from Docker Desktop. Keep the port-forward terminal
running while using Grafana. Prometheus is available directly at
`http://localhost:19090`.

## Model monitoring notes
1. Review gated pipeline decisions against completed outcomes before changing
   the threshold. Do not infer cross-repository reliability from current
   leave-one-repository-out results.

## Project structure
```
predictive-auto-deploy/
├── webhook_service/   # GitHub webhook receiver (Phase 1)
├── pipeline_engine/    # build/test/deploy orchestration (Phase 1-2)
├── ml_service/         # risk prediction API (Phase 3)
├── db/                 # schema.sql, platform.db
├── dashboard/          # Streamlit project dashboard
├── grafana/             # Grafana datasource and dashboard provisioning
├── docker-compose.yml
└── README.md
```
