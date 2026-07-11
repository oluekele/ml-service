"""Canonical behavioral feature contract.

This module is the single source of truth for the feature vector shared across
the whole framework: the synthetic data generator, the training pipeline, the
evaluation reports, and the FastAPI serving layer all import ``FEATURE_COLUMNS``
from here. The NestJS backend (``ml-prediction.service.ts``) posts exactly these
keys, in this order, so changing this list is a breaking API change.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

# Order matters: it defines the column order fed to every model.
FEATURE_COLUMNS: List[str] = [
    "duration_seconds",
    "mouse_moves",
    "mouse_clicks",
    "scroll_events",
    "keyboard_events",
    "avg_mouse_speed",
    "max_mouse_speed",
    "avg_scroll_speed",
    "scroll_depth",
    "scroll_direction_changes",
    "idle_time_seconds",
    "keystrokes_per_second",
    "click_rate",
    "event_rate",
]

# Human-readable descriptions used in reports and API docs.
FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "duration_seconds": "Total wall-clock length of the session in seconds.",
    "mouse_moves": "Number of mouse-move telemetry events.",
    "mouse_clicks": "Number of mouse-click telemetry events.",
    "scroll_events": "Number of scroll telemetry events.",
    "keyboard_events": "Number of keydown/keyup telemetry events.",
    "avg_mouse_speed": "Mean cursor speed in pixels/second.",
    "max_mouse_speed": "Peak cursor speed in pixels/second.",
    "avg_scroll_speed": "Mean scroll speed in pixels/second.",
    "scroll_depth": "Cumulative absolute scroll distance in pixels.",
    "scroll_direction_changes": "Count of scroll direction reversals.",
    "idle_time_seconds": "Total idle (no-activity) time in seconds.",
    "keystrokes_per_second": "Keyboard events per second over the session.",
    "click_rate": "Mouse clicks per second over the session.",
    "event_rate": "All telemetry events per second over the session.",
}

# Positive class = fraudulent / anomalous / bot behavior.
LABEL_LEGITIMATE = 0
LABEL_FRAUD = 1
LABEL_NAMES = {LABEL_LEGITIMATE: "legitimate", LABEL_FRAUD: "fraud"}


def to_feature_frame(records) -> pd.DataFrame:
    """Coerce one dict or a list of dicts into a DataFrame with the canonical
    column order, filling any missing feature with 0.0.

    This makes serving robust: a caller that omits a rarely-populated field
    (e.g. ``avg_scroll_speed`` when a session has no scrolling) still gets a
    valid, correctly-ordered vector instead of a hard error.
    """
    if isinstance(records, dict):
        records = [records]

    frame = pd.DataFrame(list(records))
    for column in FEATURE_COLUMNS:
        if column not in frame.columns:
            frame[column] = 0.0

    frame = frame[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return frame.astype(float)
