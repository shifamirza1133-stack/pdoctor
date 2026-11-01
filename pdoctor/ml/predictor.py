"""Loads the trained bundle and serves predictions."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from . import schema

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


class Predictor:
    def __init__(self, model_dir: Path = MODEL_DIR):
        bundle = joblib.load(model_dir / "models.joblib")
        self.models = bundle["models"]
        self.classes = bundle["classes"]
        self.best = bundle["best"]
        self.meta = json.loads((model_dir / "metrics.json").read_text())
        self.occupations = self.meta["occupations"]

    def predict(self, x: dict, model_name: str | None = None) -> dict:
        """x is keyed by dataset column names. Returns label, confidence, probabilities, per-model votes."""
        name = model_name if model_name in self.models else self.best
        row = pd.DataFrame([{c: x[c] for c in schema.FEATURES}])
        proba = self.models[name].predict_proba(row)[0]
        probs = {c: float(p) for c, p in zip(self.classes, proba)}
        label = max(probs, key=probs.get)
        votes = {}
        for n, m in self.models.items():
            p = m.predict_proba(row)[0]
            i = int(p.argmax())
            votes[n] = {"label": self.classes[i], "confidence": float(p[i])}
        return {"model": name, "label": label, "confidence": probs[label], "probs": probs, "votes": votes}
