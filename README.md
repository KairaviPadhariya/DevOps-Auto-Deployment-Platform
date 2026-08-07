# Predictive Auto Deployment Platform — Starter Scaffold

This is a Phase 1–3 starting skeleton matching the SRS: webhook receiver,
pipeline engine, and ML risk service. Deployment/monitoring/rollback
(Phases 2, 4, 5) and the dashboard (Phase 6) have placeholders marked
in the code — build those next.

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
5. **Phase 6**: Build the dashboard (Streamlit is fastest to start —
   just query the SQLite/Postgres DB directly).

## Project structure
```
predictive-auto-deploy/
├── webhook_service/   # GitHub webhook receiver (Phase 1)
├── pipeline_engine/    # build/test/deploy orchestration (Phase 1-2)
├── ml_service/         # risk prediction API (Phase 3)
├── db/                 # schema.sql, platform.db
├── dashboard/          # (empty — Phase 6)
├── docker-compose.yml
└── README.md
```
