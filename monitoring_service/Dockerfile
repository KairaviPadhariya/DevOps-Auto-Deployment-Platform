FROM python:3.14.10-slim
WORKDIR /app
COPY monitoring_service/requirements.txt monitoring_service/requirements.txt
COPY pipeline_engine/ pipeline_engine/
COPY monitoring_service/ monitoring_service/
RUN pip install --no-cache-dir -r monitoring_service/requirements.txt
