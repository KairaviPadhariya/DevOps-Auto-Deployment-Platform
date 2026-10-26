# Predictive Auto Deployment Platform

This project receives repository push webhooks and runs a build/test/deploy pipeline
with an ML risk gate before deployment. Push-triggered failure-risk predictions are
stored on the pipeline run and high-risk predictions block deployment. GitHub
`workflow_run` predictions remain available separately for outcome tracking.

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

## What's next (in build order)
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
├── docker-compose.yml
└── README.md
```
