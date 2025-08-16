import os
from typing import Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import HealthResponse, PredictRequest, PredictResponse, MetricsResponse
from app.utils import load_model, load_metrics, to_row, get_confidence

MODEL_PATH = os.getenv("MODEL_PATH", "models/diabetes_model.pkl")
METRICS_PATH = os.getenv("METRICS_PATH", "metrics/metrics.json")
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*")

app = FastAPI(title="Diabetes Prediction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[CORS_ORIGINS] if CORS_ORIGINS != "*" else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
features = None
best_model_name = None
metrics_cache: Dict = {}

@app.on_event("startup")
async def load_assets():
    global model, features, best_model_name, metrics_cache
    model, features, best_model_name = load_model(MODEL_PATH)
    metrics_cache = load_metrics(METRICS_PATH)

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ok")

@app.get("/metrics", response_model=MetricsResponse)
async def metrics():
    return MetricsResponse(**metrics_cache)

@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    # Prepare row in correct feature order
    row = to_row(features, req.model_dump())
    pred = int(model.predict(row)[0])
    conf = get_confidence(model, row)
    result = "Diabetic" if pred == 1 else "Not Diabetic"
    return PredictResponse(prediction=pred, result=result, confidence=round(conf, 4))
