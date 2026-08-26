# How to apply these changes to your existing project

This zip has ONLY the files that are new or changed (nothing from
ml_service, db, README, etc. — your existing project already has those
untouched).

## NEW files (just copy these in — they don't exist in your project yet)
- pipeline_engine/k8s_deploy.py
- k8s_manifests/deployment-template.yaml
- k8s_manifests/service-template.yaml
- monitoring_service/collector.py
- monitoring_service/anomaly_detector.py
- monitoring_service/prometheus.yml
- monitoring_service/requirements.txt

## MODIFIED files (these REPLACE your existing versions)
- pipeline_engine/pipeline.py
- webhook_service/app.py
- docker-compose.yml

## Steps

1. Unzip this into a temp folder.
2. From your project root (`predictive-auto-deploy/`), copy everything
   over, keeping the same folder structure:

```bash
# from inside the unzipped "changed_only" folder
cp -r pipeline_engine/* /path/to/your/predictive-auto-deploy/pipeline_engine/
cp -r k8s_manifests /path/to/your/predictive-auto-deploy/          # new folder
cp -r monitoring_service /path/to/your/predictive-auto-deploy/     # new folder
cp webhook_service/app.py /path/to/your/predictive-auto-deploy/webhook_service/app.py
cp docker-compose.yml /path/to/your/predictive-auto-deploy/docker-compose.yml
```

3. That's it — no DB migration needed, no other files touched.
4. Double check nothing broke:

```bash
cd /path/to/your/predictive-auto-deploy
python3 -m py_compile pipeline_engine/pipeline.py pipeline_engine/k8s_deploy.py webhook_service/app.py monitoring_service/collector.py monitoring_service/anomaly_detector.py
```
No output = no syntax errors, safe to run.

## If you're using git (recommended for the report anyway)

```bash
cd /path/to/your/predictive-auto-deploy
git checkout -b week5-6-monitoring
# copy the files as above
git add pipeline_engine/ webhook_service/app.py docker-compose.yml k8s_manifests/ monitoring_service/
git status   # confirm only the expected files show as changed/new
git commit -m "Week 5: real k8s deploy + namespace isolation; Week 6: monitoring + anomaly detection"
```
`git diff` on `pipeline_engine/pipeline.py` and `webhook_service/app.py`
also makes for a good before/after screenshot for the report.
