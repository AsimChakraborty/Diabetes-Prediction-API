import json
import os
from pathlib import Path
from typing import Dict, List
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"

DATA_PATH = "dataset/diabetes.csv"
MODEL_DIR = Path("models")
METRICS_DIR = Path("metrics")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

def build_models() -> Dict[str, Pipeline]:
    
    numeric_features = FEATURES
    scaler = ColumnTransformer(
        transformers=[("num", StandardScaler(), numeric_features)],
        remainder="drop",
    )

    models = {
        "log_reg": Pipeline([
            ("scale", scaler),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "random_forest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=400, random_state=RANDOM_STATE, class_weight="balanced_subsample"))
        ]),
        "svm": Pipeline([
            ("scale", scaler),
            ("clf", SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "knn": Pipeline([
            ("scale", scaler),
            ("clf", KNeighborsClassifier(n_neighbors=9)),
        ]),
        "decision_tree": Pipeline([
            ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"))
        ]),
    }
    return models

def evaluate(y_true, y_pred):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. Place Kaggle file as 'data/diabetes.csv'.")

    df = pd.read_csv(DATA_PATH)
    # Ensure column names (Kaggle's file already uses these)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    models = build_models()
    all_metrics: Dict[str, Dict] = {}
    best_name = None
    best_f1 = -1.0

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        m = evaluate(y_test, preds)
        all_metrics[name] = m
        print(f"{name}: {m}")
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_name = name

    assert best_name is not None
    best_model = models[best_name]

    # Save best model
    model_path = MODEL_DIR / "diabetes_model.pkl"
    joblib.dump({
        "model": best_model,
        "features": FEATURES,
        "trained_from": "training/train.py",
        "best_model_name": best_name
    }, model_path)

    # Save metrics JSON (include per-model + best)
    metrics_payload = {
        "per_model": all_metrics,
        "best_model": {
            "name": best_name,
            **all_metrics[best_name]
        }
    }
    with open(METRICS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\nSaved:")
    print(f"- Model:   {model_path}")
    print(f"- Metrics: {METRICS_DIR / 'metrics.json'}")

if __name__ == "__main__":
    main()
