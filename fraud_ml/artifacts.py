"""Filesystem layout and (de)serialisation for trained artefacts.

Keeping every path and the metadata schema in one place means the trainer,
the evaluator, and the FastAPI registry can never disagree about where a model
lives or how an anomaly score is normalised.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import joblib

ML_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ML_ROOT / "models"
REPORTS_DIR = ML_ROOT / "reports"
DATA_DIR = ML_ROOT / "data"

SCALER_PATH = MODELS_DIR / "scaler.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
DATASET_PATH = DATA_DIR / "synthetic_dataset.csv"

MODEL_FILES = {
    "isolation_forest": MODELS_DIR / "isolation_forest.joblib",
    "random_forest": MODELS_DIR / "random_forest.joblib",
    "xgboost": MODELS_DIR / "xgboost.joblib",
}


def ensure_dirs() -> None:
    for directory in (MODELS_DIR, REPORTS_DIR, DATA_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def save_model(name: str, model: Any) -> None:
    ensure_dirs()
    joblib.dump(model, MODEL_FILES[name])


def load_model(name: str) -> Any:
    return joblib.load(MODEL_FILES[name])


def save_scaler(scaler: Any) -> None:
    ensure_dirs()
    joblib.dump(scaler, SCALER_PATH)


def load_scaler() -> Any:
    return joblib.load(SCALER_PATH)


def save_metadata(metadata: Dict[str, Any]) -> None:
    ensure_dirs()
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))


def load_metadata() -> Dict[str, Any]:
    return json.loads(METADATA_PATH.read_text())


@dataclass
class AnomalyNormalizer:
    """Maps IsolationForest raw anomaly scores to a stable 0-1 range using the
    min/max observed on the training set. Higher = more anomalous."""

    raw_min: float
    raw_max: float

    def normalize(self, raw_scores):
        span = self.raw_max - self.raw_min
        if span <= 0:
            return [0.0 for _ in raw_scores]
        return [
            float(min(max((value - self.raw_min) / span, 0.0), 1.0))
            for value in raw_scores
        ]

    def as_dict(self) -> Dict[str, float]:
        return {"raw_min": self.raw_min, "raw_max": self.raw_max}

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> "AnomalyNormalizer":
        return cls(raw_min=float(data["raw_min"]), raw_max=float(data["raw_max"]))
