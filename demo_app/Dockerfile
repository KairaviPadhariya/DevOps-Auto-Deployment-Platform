FROM python:3.14.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 8080

# Default: healthy mode. Override with -e SIMULATE_ANOMALY=true for
# the rollback test.
ENV SIMULATE_ANOMALY=false

CMD ["python", "app.py"]
