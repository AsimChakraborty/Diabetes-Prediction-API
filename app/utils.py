import json
import os
from typing import Any, Dict, List

import joblib
import numpy as np

def load_model(model_path: str):
    payload = joblib.load(model_path)
    return payload["model"], payload["features"], payload.get("best_model_name", "unknown")

def load_metrics(metrics_path: str) -> Dict[str, Any]:
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            return json.load(f)
    return {"per_model": {}, "best_model": {}}

def to_row(features: List[str], payload: Dict[str, float]) -> np.ndarray:
    # keep feature order consistent
    return np.array([[payload[f] for f in features]], dtype=float)

def get_confidence(model, X_row) -> float:
    # probability of predicted class
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_row)[0]
        return float(np.max(probs))
    # fallback
    pred = int(model.predict(X_row)[0])
    return 1.0 if pred in (0,1) else 0.5
