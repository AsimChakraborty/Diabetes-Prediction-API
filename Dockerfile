FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install system deps if needed by numpy/pandas/sklearn
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first (better caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code, models, metrics (model/metrics should exist after training)
COPY app/ app/
COPY models/ models/
COPY metrics/ metrics/

# Defaults (can be overridden by Render)
ENV MODEL_PATH=models/diabetes_model.pkl
ENV METRICS_PATH=metrics/metrics.json
ENV CORS_ORIGINS=*

EXPOSE 8000

# Use Render's PORT if present; otherwise 8000 locally
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
