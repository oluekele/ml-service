"""Synthetic behavioral-biometrics dataset generator.

No large public corpus of labelled keystroke/mouse fraud sessions ships with
this project, so we synthesise a realistic, reproducible dataset that separates
*legitimate human* sessions from several *attacker/bot* archetypes. The feature
distributions are hand-tuned to mirror the real telemetry the NestJS backend
extracts (see ``features.extractTrainingVector`` on the backend), and deliberate
class overlap is injected so evaluation metrics are realistic (~0.9), not a
trivially-perfect 1.0.

Archetypes for the fraud (positive) class:

* ``scripted_bot``  - browser automation: teleporting/absent mouse, superhuman
  event rates, no idle time, near-zero scroll direction changes.
* ``credential_stuffing`` - very short, hyper-regular sessions that rush toward a
  sensitive action; high click cadence, almost no exploration.
* ``headless_crawler`` - keyboard-driven, no mouse or scroll, uniform timing.

Everything is driven by a single ``numpy`` ``Generator`` seeded from ``seed`` so
runs are byte-for-byte reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS, LABEL_FRAUD, LABEL_LEGITIMATE

FRAUD_ARCHETYPES = ("scripted_bot", "credential_stuffing", "headless_crawler")


@dataclass
class DatasetConfig:
    n_samples: int = 4000
    fraud_ratio: float = 0.4  # share of positive (fraud) rows
    seed: int = 42
    # Fraction of each class drawn from the "hard" overlapping distribution,
    # producing ambiguous rows that keep metrics honest (not a trivial 1.0).
    hard_case_ratio: float = 0.22


def _clip(values: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.clip(values, low, high)


def _legitimate_session(rng: np.random.Generator, hard: bool) -> dict:
    """A genuine human: correlated, noisy, human-paced interactions."""
    duration = float(_clip(rng.lognormal(mean=4.6, sigma=0.7), 15, 1800))

    # Activity scales with how long the person stayed.
    activity = duration / 60.0
    mouse_moves = int(_clip(rng.normal(70 * activity, 25 * activity + 5), 3, 6000))
    mouse_clicks = int(_clip(rng.normal(6 * activity, 2 * activity + 1), 0, 400))
    scroll_events = int(_clip(rng.normal(20 * activity, 8 * activity + 2), 0, 2000))
    keyboard_events = int(_clip(rng.normal(30 * activity, 15 * activity + 2), 0, 3000))

    avg_mouse_speed = float(_clip(rng.normal(230, 70), 40, 750))
    max_mouse_speed = float(_clip(avg_mouse_speed * rng.uniform(2.5, 5.0), 100, 4000))
    avg_scroll_speed = float(_clip(rng.normal(180, 60), 20, 900))
    scroll_depth = float(_clip(rng.normal(1400 * activity, 500), 0, 60000))
    scroll_direction_changes = int(_clip(rng.normal(5 * activity, 2), 0, 300))
    idle_time_seconds = float(_clip(rng.gamma(2.0, 8.0), 0, duration * 0.9))

    keystrokes_per_second = float(_clip(keyboard_events / duration, 0.0, 1.5))
    click_rate = float(_clip(mouse_clicks / duration, 0.0, 1.0))
    total_events = mouse_moves + mouse_clicks + scroll_events + keyboard_events
    event_rate = float(_clip(total_events / duration, 0.05, 8.0))

    row = {
        "duration_seconds": duration,
        "mouse_moves": mouse_moves,
        "mouse_clicks": mouse_clicks,
        "scroll_events": scroll_events,
        "keyboard_events": keyboard_events,
        "avg_mouse_speed": avg_mouse_speed,
        "max_mouse_speed": max_mouse_speed,
        "avg_scroll_speed": avg_scroll_speed,
        "scroll_depth": scroll_depth,
        "scroll_direction_changes": scroll_direction_changes,
        "idle_time_seconds": idle_time_seconds,
        "keystrokes_per_second": keystrokes_per_second,
        "click_rate": click_rate,
        "event_rate": event_rate,
    }
    if hard:
        # A hurried but genuine human that superficially resembles a bot:
        # short, low-idle, fast, few scroll reversals. These overlap the fraud
        # distribution and are what keep supervised metrics realistic (< 1.0).
        row["duration_seconds"] = float(_clip(duration * rng.uniform(0.15, 0.35), 8, 90))
        row["idle_time_seconds"] = float(_clip(idle_time_seconds * rng.uniform(0.0, 0.15), 0, 5))
        row["event_rate"] = float(_clip(event_rate * rng.uniform(1.8, 3.2), 0.05, 18.0))
        row["avg_mouse_speed"] = float(_clip(avg_mouse_speed * rng.uniform(1.6, 2.6), 40, 1400))
        row["max_mouse_speed"] = float(_clip(row["avg_mouse_speed"] * rng.uniform(1.4, 2.2), 100, 4000))
        row["scroll_direction_changes"] = int(_clip(scroll_direction_changes * 0.3, 0, 3))
        row["keystrokes_per_second"] = float(_clip(keystrokes_per_second * rng.uniform(2.0, 5.0), 0.0, 3.0))
    return row


def _fraud_session(rng: np.random.Generator, archetype: str, hard: bool) -> dict:
    if archetype == "scripted_bot":
        duration = float(_clip(rng.lognormal(mean=2.6, sigma=0.6), 2, 120))
        no_mouse = rng.random() < 0.5
        mouse_moves = 0 if no_mouse else int(_clip(rng.normal(8, 5), 0, 60))
        mouse_clicks = int(_clip(rng.normal(4, 3), 0, 200))
        scroll_events = int(_clip(rng.normal(1, 2), 0, 20))
        keyboard_events = int(_clip(rng.normal(40, 30), 0, 4000))
        avg_mouse_speed = 0.0 if no_mouse else float(_clip(rng.normal(1800, 700), 600, 6000))
        max_mouse_speed = 0.0 if no_mouse else float(_clip(avg_mouse_speed * rng.uniform(1.0, 1.6), 600, 9000))
        avg_scroll_speed = float(_clip(rng.normal(30, 40), 0, 1500))
        scroll_depth = float(_clip(rng.normal(50, 80), 0, 4000))
        scroll_direction_changes = int(_clip(rng.normal(0.3, 0.6), 0, 5))
        idle_time_seconds = float(_clip(rng.gamma(1.0, 0.3), 0, 3))
    elif archetype == "credential_stuffing":
        duration = float(_clip(rng.normal(6, 2.5), 1.5, 25))
        mouse_moves = int(_clip(rng.normal(4, 3), 0, 40))
        mouse_clicks = int(_clip(rng.normal(6, 2), 1, 60))
        scroll_events = int(_clip(rng.normal(0.5, 1), 0, 8))
        keyboard_events = int(_clip(rng.normal(24, 8), 2, 200))
        avg_mouse_speed = float(_clip(rng.normal(500, 250), 0, 3000))
        max_mouse_speed = float(_clip(avg_mouse_speed * rng.uniform(1.2, 2.0), 0, 4000))
        avg_scroll_speed = float(_clip(rng.normal(10, 20), 0, 400))
        scroll_depth = float(_clip(rng.normal(20, 40), 0, 1500))
        scroll_direction_changes = int(_clip(rng.normal(0.2, 0.5), 0, 4))
        idle_time_seconds = float(_clip(rng.gamma(1.0, 0.2), 0, 2))
    else:  # headless_crawler
        duration = float(_clip(rng.lognormal(mean=3.2, sigma=0.5), 5, 300))
        mouse_moves = 0
        mouse_clicks = 0
        scroll_events = 0
        keyboard_events = int(_clip(rng.normal(120, 60), 5, 5000))
        avg_mouse_speed = 0.0
        max_mouse_speed = 0.0
        avg_scroll_speed = 0.0
        scroll_depth = 0.0
        scroll_direction_changes = 0
        idle_time_seconds = float(_clip(rng.gamma(1.0, 0.4), 0, 5))

    keystrokes_per_second = float(_clip(keyboard_events / duration, 0.0, 25.0))
    click_rate = float(_clip(mouse_clicks / duration, 0.0, 20.0))
    total_events = mouse_moves + mouse_clicks + scroll_events + keyboard_events
    event_rate = float(_clip(total_events / duration, 0.05, 60.0))

    row = {
        "duration_seconds": duration,
        "mouse_moves": mouse_moves,
        "mouse_clicks": mouse_clicks,
        "scroll_events": scroll_events,
        "keyboard_events": keyboard_events,
        "avg_mouse_speed": avg_mouse_speed,
        "max_mouse_speed": max_mouse_speed,
        "avg_scroll_speed": avg_scroll_speed,
        "scroll_depth": scroll_depth,
        "scroll_direction_changes": scroll_direction_changes,
        "idle_time_seconds": idle_time_seconds,
        "keystrokes_per_second": keystrokes_per_second,
        "click_rate": click_rate,
        "event_rate": event_rate,
    }
    if hard:
        # A stealthy, human-mimicking attacker: it deliberately slows down, adds
        # idle time, throttles its keystroke rate, and injects some mouse motion
        # and scrolling to blend in. This overlaps the legitimate distribution.
        row["duration_seconds"] = float(_clip(duration * rng.uniform(3.0, 8.0), 20, 700))
        row["idle_time_seconds"] = float(_clip(rng.gamma(2.0, 6.0), 0, 90))
        row["keystrokes_per_second"] = float(_clip(keystrokes_per_second * rng.uniform(0.05, 0.2), 0.0, 1.2))
        row["event_rate"] = float(_clip(event_rate * rng.uniform(0.1, 0.3), 0.05, 4.0))
        row["mouse_moves"] = int(_clip(rng.normal(60, 25), 5, 400))
        row["scroll_events"] = int(_clip(rng.normal(18, 8), 2, 200))
        row["scroll_direction_changes"] = int(_clip(rng.normal(4, 2), 0, 30))
        row["avg_mouse_speed"] = float(_clip(rng.normal(230, 70), 60, 700))
        row["max_mouse_speed"] = float(_clip(row["avg_mouse_speed"] * rng.uniform(2.5, 4.5), 150, 3000))
        row["avg_scroll_speed"] = float(_clip(rng.normal(180, 60), 20, 700))
    return row


def generate_dataset(config: DatasetConfig | None = None) -> pd.DataFrame:
    """Return a shuffled DataFrame of ``FEATURE_COLUMNS`` plus ``label`` (0/1)
    and ``archetype`` (for exploratory analysis)."""
    config = config or DatasetConfig()
    rng = np.random.default_rng(config.seed)

    n_fraud = int(round(config.n_samples * config.fraud_ratio))
    n_legit = config.n_samples - n_fraud

    rows: list[dict] = []

    for _ in range(n_legit):
        hard = rng.random() < config.hard_case_ratio
        row = _legitimate_session(rng, hard)
        row["label"] = LABEL_LEGITIMATE
        row["archetype"] = "human_hard" if hard else "human"
        rows.append(row)

    for _ in range(n_fraud):
        hard = rng.random() < config.hard_case_ratio
        archetype = FRAUD_ARCHETYPES[int(rng.integers(0, len(FRAUD_ARCHETYPES)))]
        row = _fraud_session(rng, archetype, hard)
        row["label"] = LABEL_FRAUD
        row["archetype"] = f"{archetype}_hard" if hard else archetype
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame = frame.sample(frac=1.0, random_state=config.seed).reset_index(drop=True)

    ordered = FEATURE_COLUMNS + ["label", "archetype"]
    return frame[ordered]


if __name__ == "__main__":
    df = generate_dataset()
    print(df.groupby("archetype").size())
    print(df["label"].value_counts(normalize=True).round(3).to_dict())
