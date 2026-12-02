"""Crop recommendation from soil + weather readings (Random Forest).

Expected CSV columns (e.g. the Kaggle "Crop Recommendation" dataset):
    N, P, K, temperature, humidity, ph, rainfall, label

Train:   uv run python -m cropbot.recommendation.recommend data/Crop_recommendation.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
MODEL_PATH = Path("models/crop_rf.joblib")


def train(csv_path: str, out: Path = MODEL_PATH) -> float:
    df = pd.read_csv(csv_path)
    x_tr, x_te, y_tr, y_te = train_test_split(
        df[FEATURES], df["label"], test_size=0.2, random_state=0, stratify=df["label"]
    )
    model = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0)
    model.fit(x_tr, y_tr)
    acc = accuracy_score(y_te, model.predict(x_te))
    out.parent.mkdir(exist_ok=True)
    joblib.dump(model, out)
    return acc


def recommend(readings: dict, min_conf: float = 0.60, top_k: int = 3, path: Path = MODEL_PATH) -> dict:
    """Return top crops with probabilities, or UNSURE if the model is not confident."""
    model = joblib.load(path)
    row = pd.DataFrame([[readings[f] for f in FEATURES]], columns=FEATURES)
    probs = model.predict_proba(row)[0]
    ranked = sorted(zip(model.classes_, probs), key=lambda t: t[1], reverse=True)[:top_k]
    top = [(str(c), round(float(p), 3)) for c, p in ranked]
    status = "CONFIRMED" if top[0][1] >= min_conf else "UNSURE"
    return {"status": status, "top": top}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m cropbot.recommendation.recommend <csv>")
    print(f"Test accuracy: {train(sys.argv[1]):.3f}  (saved to {MODEL_PATH})")
