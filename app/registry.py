"""Model registry: loads trained artefacts once and serves predictions.

The registry fuses all three models per request:

* the **served classifier** (XGBoost by default) provides the fraud probability,
* **Isolation Forest** provides an independent anomaly score, and
* **Random Forest** is reported alongside for transparency/comparison.

The classifier probability and anomaly score are then fused by ``fraud_ml.risk``
into a risk score, level, and adaptive decision.
"""

from __future__ import annotations

from typing import Dict

from fraud_ml.artifacts import (
    AnomalyNormalizer,
    load_metadata,
    load_model,
    load_scaler,
)
from fraud_ml.features import to_feature_frame
from fraud_ml.risk import assess


class ModelRegistry:
    def __init__(self) -> None:
        self._loaded = False
        self.metadata: dict = {}

    def load(self) -> None:
        self.metadata = load_metadata()
        self.scaler = load_scaler()
        self.iso = load_model("isolation_forest")
        self.rf = load_model("random_forest")
        self.xgb = load_model("xgboost")
        self.normalizer = AnomalyNormalizer.from_dict(self.metadata["anomaly_normalizer"])
        self.default_classifier = self.metadata.get("default_classifier", "xgboost")
        self._loaded = True

    @property
    def ready(self) -> bool:
        return self._loaded

    def _label(self, is_fraud: bool) -> str:
        return "fraud" if is_fraud else "legitimate"

    def predict(self, features: Dict[str, float]) -> dict:
        if not self._loaded:
            self.load()

        frame = to_feature_frame(features)
        scaled = self.scaler.transform(frame)

        rf_proba = float(self.rf.predict_proba(frame)[0, 1])
        xgb_proba = float(self.xgb.predict_proba(frame)[0, 1])
        anomaly_score = float(self.normalizer.normalize(-self.iso.score_samples(scaled))[0])
        iso_is_anomaly = bool(self.iso.predict(scaled)[0] == -1)

        served = self.default_classifier
        fraud_probability = xgb_proba if served == "xgboost" else rf_proba

        assessment = assess(fraud_probability, anomaly_score)
        is_fraud = assessment.decision != "allow"

        models = {
            "isolation_forest": {
                "fraud_probability": round(anomaly_score, 4),
                "prediction": self._label(iso_is_anomaly),
            },
            "random_forest": {
                "fraud_probability": round(rf_proba, 4),
                "prediction": self._label(rf_proba >= 0.5),
            },
            "xgboost": {
                "fraud_probability": round(xgb_proba, 4),
                "prediction": self._label(xgb_proba >= 0.5),
            },
        }

        return {
            "prediction": self._label(is_fraud),
            "confidence": round(fraud_probability, 4),
            "probabilities": {
                "legitimate": round(1 - fraud_probability, 4),
                "fraud": round(fraud_probability, 4),
            },
            "risk_score": assessment.risk_score,
            "risk_level": assessment.risk_level,
            "decision": assessment.decision,
            "anomaly_score": round(anomaly_score, 4),
            "fraud_probability": round(fraud_probability, 4),
            "models": models,
            "served_by": served,
        }


registry = ModelRegistry()
