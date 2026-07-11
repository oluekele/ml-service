"""Unit tests for the feature contract, generator, and risk logic."""

from fraud_ml.data import DatasetConfig, generate_dataset
from fraud_ml.features import FEATURE_COLUMNS, to_feature_frame
from fraud_ml.risk import assess


def test_feature_frame_orders_and_fills_missing():
    frame = to_feature_frame({"mouse_moves": 10, "unknown_key": 99})
    assert list(frame.columns) == FEATURE_COLUMNS
    assert frame.loc[0, "mouse_moves"] == 10
    # Missing feature defaulted to 0, unknown key dropped.
    assert frame.loc[0, "duration_seconds"] == 0.0


def test_generator_is_reproducible_and_balanced():
    config = DatasetConfig(n_samples=500, fraud_ratio=0.4, seed=1)
    a = generate_dataset(config)
    b = generate_dataset(config)

    assert len(a) == 500
    assert a.equals(b)  # deterministic
    fraud_ratio = a["label"].mean()
    assert 0.38 <= fraud_ratio <= 0.42
    assert set(a["label"].unique()) == {0, 1}


def test_risk_assess_thresholds():
    low = assess(fraud_probability=0.02, anomaly_score=0.05)
    assert low.risk_level == "low"
    assert low.decision == "allow"

    high = assess(fraud_probability=0.95, anomaly_score=0.9)
    assert high.risk_level == "critical"
    assert high.decision == "block"

    mid = assess(fraud_probability=0.5, anomaly_score=0.4)
    assert mid.decision in {"challenge", "block"}
