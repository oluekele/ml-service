"""Pydantic request/response models for the FastAPI service."""

from __future__ import annotations

from typing import Dict

from pydantic import BaseModel, Field


class FeatureVector(BaseModel):
    """Behavioral feature vector posted by the backend.

    Every field is optional and defaults to 0.0 so a session missing a rarely
    populated signal (e.g. no scrolling) still yields a valid prediction.
    """

    duration_seconds: float = 0.0
    mouse_moves: float = 0.0
    mouse_clicks: float = 0.0
    scroll_events: float = 0.0
    keyboard_events: float = 0.0
    avg_mouse_speed: float = 0.0
    max_mouse_speed: float = 0.0
    avg_scroll_speed: float = 0.0
    scroll_depth: float = 0.0
    scroll_direction_changes: float = 0.0
    idle_time_seconds: float = 0.0
    keystrokes_per_second: float = 0.0
    click_rate: float = 0.0
    event_rate: float = 0.0

    model_config = {
        "json_schema_extra": {
            "example": {
                "duration_seconds": 180,
                "mouse_moves": 210,
                "mouse_clicks": 8,
                "scroll_events": 34,
                "keyboard_events": 60,
                "avg_mouse_speed": 240,
                "max_mouse_speed": 1100,
                "avg_scroll_speed": 190,
                "scroll_depth": 4200,
                "scroll_direction_changes": 7,
                "idle_time_seconds": 22,
                "keystrokes_per_second": 0.33,
                "click_rate": 0.044,
                "event_rate": 1.7,
            }
        }
    }


class ModelOutput(BaseModel):
    fraud_probability: float
    prediction: str


class PredictionResponse(BaseModel):
    # --- Backward-compatible fields consumed by the NestJS backend ---
    prediction: str = Field(..., description="'fraud' or 'legitimate' (ensemble).")
    confidence: float = Field(..., description="Fraud probability of the served classifier.")
    probabilities: Dict[str, float]

    # --- Adaptive risk-based authentication fields ---
    risk_score: float
    risk_level: str
    decision: str
    anomaly_score: float
    fraud_probability: float

    # --- Per-model breakdown for comparison / transparency ---
    models: Dict[str, ModelOutput]
    served_by: str
