# Complete Deployment Guide: From New Repo to Deploy

End-to-end commands for deploying a new repository through the **Predictive Auto-Deploy Platform**.

---

## Prerequisites

Make sure all three services are running in separate terminals:

```bash
# Terminal 1 — Webhook Service (port 8001)
cd /Users/kairavipadhariya/Documents/Sem-5/SGP/predictive-auto-deploy
uvicorn webhook_service.app:app --reload --port 8001

# Terminal 2 — ML Risk Service (port 8002)
cd /Users/kairavipadhariya/Documents/Sem-5/SGP/predictive-auto-deploy
uvicorn ml_service.app:app --reload --port 8002
```

Also make sure the database exists with the schema applied:

```bash
cd /Users/kairavipadhariya/Documents/Sem-5/SGP/predictive-auto-deploy
sqlite3 db/platform.db < db/schema.sql
```

---

## Step 1 — Connect (Register) Your Repository

Register your GitHub repo with the platform. Replace the URL with your actual repo:

```bash
curl -s -X POST "http://localhost:8001/repositories/connect?github_url=https://github.com/YOUR-USERNAME/YOUR-REPO.git" | python3 -m json.tool
```

**Expected response:**
```json
{
    "status": "connected",
    "repository_id": 1,
    "repository_name": "YOUR-REPO",
    "webhook_secret": "a1b2c3d4e5..."
}
```

> [!IMPORTANT]
> Save the `webhook_secret` from the response — you'll need it to sign webhook payloads (or configure it in GitHub's webhook settings).

---

## Step 2 — Verify the Repository Was Registered

```bash
sqlite3 -header -column db/platform.db \
  "SELECT id, name, github_url, has_dockerfile, connected_at FROM repositories;"
```

---

## Step 3 — Simulate a GitHub Push (Trigger the Pipeline)

### 3a. Prepare the webhook payload

```bash
PAYLOAD='{
  "ref": "refs/heads/main",
  "after": "abc1234567890",
  "repository": {
    "clone_url": "https://github.com/YOUR-USERNAME/YOUR-REPO.git"
  },
  "head_commit": {
    "message": "feat: add user authentication"
  }
}'
```

> [!NOTE]
> The `clone_url` in the payload **must exactly match** the `github_url` you used in Step 1, otherwise you'll get a `404 Repository not connected` error.

### 3b. Generate the HMAC signature

Use the **webhook secret from Step 1** (or `changeme` if using the default):

```bash
SIG=$(echo -n "$PAYLOAD" | openssl dgst -sha256 -hmac "changeme" | awk '{print $NF}')
```

### 3c. Send the webhook

```bash
curl -s -X POST "http://localhost:8001/webhook/github" \
  -H "Content-Type: application/json" \
  -H "X-GitHub-Event: push" \
  -H "X-Hub-Signature-256: sha256=$SIG" \
  -d "$PAYLOAD" | python3 -m json.tool
```

**Expected response:**
```json
{
    "status": "accepted",
    "pipeline_run_id": 1
}
```

---

## Step 4 — Check Pipeline Run Status

Wait a few seconds (the pipeline runs in the background), then:

```bash
sqlite3 -header -column db/platform.db \
  "SELECT id, repository_id, commit_sha, build_status, risk_score, test_pass_rate, build_time_sec FROM pipeline_runs;"
```

| Column | Meaning |
|---|---|
| `build_status` | `pending` → `running` → `passed` or `failed` |
| `risk_score` | 0.0–1.0 (from ML service; deploys if < 0.7) |
| `test_pass_rate` | 1.0 = all tests passed |

---

## Step 5 — Check Deployment Status

If the risk score was below 0.7, the app is auto-deployed:

```bash
sqlite3 -header -column db/platform.db \
  "SELECT id, pipeline_run_id, status, image_tag, deployed_at FROM deployments;"
```

| `status` value | Meaning |
|---|---|
| `deploying` | Deployment in progress |
| `live` | Successfully deployed ✅ |
| `failed` | Deployment failed |
| `rolled_back` | Was rolled back |

---

## Step 6 — Check the ML Risk Explanation

```bash
sqlite3 -header -column db/platform.db \
  "SELECT id, risk_score, risk_explanation FROM pipeline_runs WHERE id = 1;"
```

---

## Step 7 — Check the ML Service Health

```bash
curl -s http://localhost:8002/health | python3 -m json.tool
```

---

## All-in-One Quick Script

Copy-paste this entire block to go from connect → deploy in one shot:

```bash
cd /Users/kairavipadhariya/Documents/Sem-5/SGP/predictive-auto-deploy

# 1. Connect the repo
curl -s -X POST "http://localhost:8001/repositories/connect?github_url=https://github.com/test-user/my-app.git" | python3 -m json.tool

# 2. Prepare & send webhook
PAYLOAD='{
  "ref": "refs/heads/main",
  "after": "a1b2c3d4e5f6",
  "repository": {
    "clone_url": "https://github.com/test-user/my-app.git"
  },
  "head_commit": {
    "message": "feat: initial release"
  }
}'

SIG=$(echo -n "$PAYLOAD" | openssl dgst -sha256 -hmac "changeme" | awk '{print $NF}')

curl -s -X POST "http://localhost:8001/webhook/github" \
  -H "Content-Type: application/json" \
  -H "X-GitHub-Event: push" \
  -H "X-Hub-Signature-256: sha256=$SIG" \
  -d "$PAYLOAD" | python3 -m json.tool

# 3. Wait for background pipeline to finish
sleep 5

# 4. Check results
echo "=== Pipeline Runs ==="
sqlite3 -header -column db/platform.db \
  "SELECT id, build_status, risk_score, test_pass_rate FROM pipeline_runs ORDER BY id DESC LIMIT 5;"

echo ""
echo "=== Deployments ==="
sqlite3 -header -column db/platform.db \
  "SELECT id, pipeline_run_id, status, image_tag, deployed_at FROM deployments ORDER BY id DESC LIMIT 5;"
```

---

## How the Flow Works

```mermaid
sequenceDiagram
    participant You
    participant Webhook as Webhook Service<br/>:8001
    participant DB as SQLite DB
    participant Pipeline as Pipeline Engine
    participant ML as ML Service<br/>:8002

    You->>Webhook: POST /repositories/connect
    Webhook->>DB: INSERT into repositories

    You->>Webhook: POST /webhook/github (push event)
    Webhook->>Webhook: Verify HMAC signature
    Webhook->>DB: INSERT pipeline_run (status=pending)
    Webhook-->>You: 200 {status: accepted}

    Webhook->>Pipeline: run_pipeline(run_id) [background]
    Pipeline->>DB: UPDATE status → running
    Pipeline->>Pipeline: Build & test (or simulate in DEMO_MODE)
    Pipeline->>ML: POST /predict-risk
    ML-->>Pipeline: {risk_score, explanation}
    Pipeline->>DB: UPDATE risk_score

    alt risk_score < 0.7
        Pipeline->>DB: INSERT deployment (status=live) ✅
    else risk_score >= 0.7
        Pipeline->>Pipeline: Block deploy ❌
    end
```
