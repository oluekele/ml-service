"""Train the three-model behavioral-biometrics ensemble.

Models
------
* **Isolation Forest** (primary / unsupervised) - fit on *legitimate sessions
  only* so it learns the shape of normal behavior and flags anything unusual,
  even attacks never seen at training time.
* **Random Forest** (supervised baseline).
* **XGBoost** (supervised gradient boosting) - for comparative evaluation.

Run:
    python -m fraud_ml.train            # generate data + train + persist
    python -m fraud_ml.train --samples 8000 --seed 7
"""

from __future__ import annotations

import argparse
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .artifacts import (
    DATASET_PATH,
    AnomalyNormalizer,
    ensure_dirs,
    save_metadata,
    save_model,
    save_scaler,
)
from .data import DatasetConfig, generate_dataset
from .features import FEATURE_COLUMNS, LABEL_LEGITIMATE

TEST_SIZE = 0.25


def build_split(
    df: pd.DataFrame, seed: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Deterministic stratified train/test split shared by trainer and evaluator."""
    X = df[FEATURE_COLUMNS]
    y = df["label"].astype(int)
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=seed, stratify=y
    )


def train_models(df: pd.DataFrame, seed: int) -> dict:
    X_train, X_test, y_train, y_test = build_split(df, seed)

    # Scaler is fit on the training features only (no leakage) and reused by the
    # Isolation Forest and for anomaly-score normalisation.
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)

    # --- Isolation Forest: learn "normal" from legitimate sessions only ---
    legit_mask = (y_train == LABEL_LEGITIMATE).to_numpy()
    contamination = float(np.clip((y_train == 1).mean(), 0.01, 0.5))
    iso = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=seed,
        n_jobs=-1,
    )
    iso.fit(X_train_scaled[legit_mask])

    # Anomaly score = -score_samples (higher => more anomalous). Normalise using
    # the spread observed across the full training set.
    train_anomaly_raw = -iso.score_samples(X_train_scaled)
    normalizer = AnomalyNormalizer(
        raw_min=float(train_anomaly_raw.min()),
        raw_max=float(train_anomaly_raw.max()),
    )

    # --- Random Forest (supervised) ---
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    # --- XGBoost (supervised) ---
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    scale_pos_weight = (neg / pos) if pos else 1.0
    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb.fit(X_train, y_train)

    # --- Persist everything ---
    ensure_dirs()
    save_scaler(scaler)
    save_model("isolation_forest", iso)
    save_model("random_forest", rf)
    save_model("xgboost", xgb)

    save_metadata(
        {
            "feature_columns": FEATURE_COLUMNS,
            "primary_model": "isolation_forest",
            "default_classifier": "xgboost",
            "test_size": TEST_SIZE,
            "seed": seed,
            "contamination": contamination,
            "anomaly_normalizer": normalizer.as_dict(),
            "class_balance": {
                "train_legitimate": neg,
                "train_fraud": pos,
            },
        }
    )

    return {
        "scaler": scaler,
        "isolation_forest": iso,
        "random_forest": rf,
        "xgboost": xgb,
        "normalizer": normalizer,
        "split": (X_train, X_test, y_train, y_test),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fraud-detection ensemble.")
    parser.add_argument("--samples", type=int, default=4000)
    parser.add_argument("--fraud-ratio", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = DatasetConfig(
        n_samples=args.samples, fraud_ratio=args.fraud_ratio, seed=args.seed
    )
    df = generate_dataset(config)

    ensure_dirs()
    df.to_csv(DATASET_PATH, index=False)
    print(f"Synthetic dataset written to {DATASET_PATH} ({len(df)} rows)")
    print(df["archetype"].value_counts().to_string())

    train_models(df, seed=args.seed)
    print("\nModels trained and saved to models/. Run `python -m fraud_ml.evaluate` next.")


if __name__ == "__main__":
    main()
