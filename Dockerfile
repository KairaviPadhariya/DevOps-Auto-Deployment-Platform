FROM python:3.11-slim

WORKDIR /app

COPY webhook_service/requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY webhook_service ./webhook_service
COPY pipeline_engine ./pipeline_engine
COPY k8s_manifests ./k8s_manifests
COPY db ./db

EXPOSE 8080

CMD ["uvicorn", "webhook_service.app:app", "--host", "0.0.0.0", "--port", "8080"]
