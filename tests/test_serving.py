"""Integration tests for the registry + FastAPI service.

These require trained artefacts; they skip cleanly if `python -m fraud_ml.train`
has not been run yet.
"""

import pytest

from fraud_ml.artifacts import METADATA_PATH

pytestmark = pytest.mark.skipif(
    not METADATA_PATH.exists(),
    reason="Models not trained yet; run `python -m fraud_ml.train`.",
)

# Clearly-human session: long, exploratory, human-paced.
HUMAN = {
    "duration_seconds": 320,
    "mouse_moves": 380,
    "mouse_clicks": 14,
    "scroll_events": 55,
    "keyboard_events": 90,
    "avg_mouse_speed": 240,
    "max_mouse_speed": 1050,
    "avg_scroll_speed": 185,
    "scroll_depth": 6500,
    "scroll_direction_changes": 9,
    "idle_time_seconds": 30,
    "keystrokes_per_second": 0.28,
    "click_rate": 0.043,
    "event_rate": 1.6,
}

# Clearly-scripted bot: short, no mouse/scroll, superhuman keystroke rate.
BOT = {
    "duration_seconds": 6,
    "mouse_moves": 0,
    "mouse_clicks": 5,
    "scroll_events": 0,
    "keyboard_events": 120,
    "avg_mouse_speed": 0,
    "max_mouse_speed": 0,
    "avg_scroll_speed": 0,
    "scroll_depth": 0,
    "scroll_direction_changes": 0,
    "idle_time_seconds": 0,
    "keystrokes_per_second": 20,
    "click_rate": 0.83,
    "event_rate": 20.8,
}


def test_registry_separates_human_from_bot():
    from app.registry import registry

    human = registry.predict(HUMAN)
    bot = registry.predict(BOT)

    assert human["decision"] == "allow"
    assert bot["decision"] in {"challenge", "block"}
    assert bot["risk_score"] > human["risk_score"]
    assert set(human["probabilities"]) == {"legitimate", "fraud"}


def test_predict_endpoint():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        assert client.get("/health").json()["models_loaded"] is True
        response = client.post("/predict", json=BOT)
        assert response.status_code == 200
        body = response.json()
        assert body["decision"] in {"challenge", "block"}
        assert "isolation_forest" in body["models"]
