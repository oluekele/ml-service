"""Risk scoring and adaptive-authentication decision mapping.

Translates model outputs (a supervised fraud probability plus an unsupervised
anomaly score) into the artefacts the adaptive framework acts on:

* ``risk_score``  - an interpretable 0-100 number.
* ``risk_level``  - ``low`` | ``medium`` | ``high`` | ``critical``.
* ``decision``    - ``allow`` | ``challenge`` | ``block`` (the adaptive action).

The fusion is a weighted blend so a session flagged by *either* the classifier
or the anomaly detector is escalated, which matches the framework's goal of
proactively catching behavior it has never explicitly been trained on.
"""

from __future__ import annotations

from dataclasses import dataclass

# Weight on the supervised classifier vs. the unsupervised anomaly detector.
CLASSIFIER_WEIGHT = 0.65
ANOMALY_WEIGHT = 0.35

# risk_score thresholds -> level
LEVEL_THRESHOLDS = (
    (80, "critical"),
    (60, "high"),
    (30, "medium"),
    (0, "low"),
)

# risk_level -> adaptive decision
LEVEL_DECISIONS = {
    "low": "allow",
    "medium": "challenge",
    "high": "challenge",
    "critical": "block",
}


@dataclass
class RiskAssessment:
    risk_score: float
    risk_level: str
    decision: str
    fraud_probability: float
    anomaly_score: float

    def as_dict(self) -> dict:
        return {
            "risk_score": round(self.risk_score, 2),
            "risk_level": self.risk_level,
            "decision": self.decision,
            "fraud_probability": round(self.fraud_probability, 4),
            "anomaly_score": round(self.anomaly_score, 4),
        }


def level_for_score(risk_score: float) -> str:
    for threshold, level in LEVEL_THRESHOLDS:
        if risk_score >= threshold:
            return level
    return "low"


def assess(fraud_probability: float, anomaly_score: float) -> RiskAssessment:
    """Fuse a fraud probability (0-1) and a normalised anomaly score (0-1,
    higher = more anomalous) into a full risk assessment."""
    fraud_probability = float(min(max(fraud_probability, 0.0), 1.0))
    anomaly_score = float(min(max(anomaly_score, 0.0), 1.0))

    blended = CLASSIFIER_WEIGHT * fraud_probability + ANOMALY_WEIGHT * anomaly_score
    risk_score = round(blended * 100, 2)
    risk_level = level_for_score(risk_score)
    decision = LEVEL_DECISIONS[risk_level]

    return RiskAssessment(
        risk_score=risk_score,
        risk_level=risk_level,
        decision=decision,
        fraud_probability=fraud_probability,
        anomaly_score=anomaly_score,
    )
