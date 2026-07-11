"""Comparative evaluation of the three models.

Regenerates the exact training split (same seed) so metrics are computed on the
held-out test set the models never saw, then writes:

* ``reports/metrics.json``          - machine-readable metrics for every model.
* ``reports/evaluation_report.md``  - a human-readable comparison table.
* ``reports/confusion_matrices.png``- confusion matrix per model.
* ``reports/roc_curves.png``        - ROC curves on one axis.
* ``reports/feature_importance.png``- RF vs XGB feature importances.

Run:
    python -m fraud_ml.evaluate
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .artifacts import (
    DATASET_PATH,
    REPORTS_DIR,
    AnomalyNormalizer,
    ensure_dirs,
    load_metadata,
    load_model,
    load_scaler,
)
from .data import DatasetConfig, generate_dataset
from .features import FEATURE_COLUMNS
from .train import build_split

MODEL_LABELS = {
    "isolation_forest": "Isolation Forest (primary)",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def _load_dataset(seed: int) -> pd.DataFrame:
    if DATASET_PATH.exists():
        return pd.read_csv(DATASET_PATH)
    return generate_dataset(DatasetConfig(seed=seed))


def _metrics(y_true, y_pred, y_score) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_score), 4),
        "false_alarm_rate": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
        "false_negative_rate": round(fn / (fn + tp), 4) if (fn + tp) else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate() -> dict:
    ensure_dirs()
    metadata = load_metadata()
    seed = int(metadata.get("seed", 42))

    df = _load_dataset(seed)
    _, X_test, _, y_test = build_split(df, seed)

    scaler = load_scaler()
    iso = load_model("isolation_forest")
    rf = load_model("random_forest")
    xgb = load_model("xgboost")
    normalizer = AnomalyNormalizer.from_dict(metadata["anomaly_normalizer"])

    X_test_scaled = scaler.transform(X_test)

    # Isolation Forest: predict() returns 1 (normal) / -1 (anomaly).
    iso_pred = np.where(iso.predict(X_test_scaled) == -1, 1, 0)
    iso_score = np.array(normalizer.normalize(-iso.score_samples(X_test_scaled)))

    rf_pred = rf.predict(X_test)
    rf_score = rf.predict_proba(X_test)[:, 1]

    xgb_pred = xgb.predict(X_test)
    xgb_score = xgb.predict_proba(X_test)[:, 1]

    results = {
        "isolation_forest": {"pred": iso_pred, "score": iso_score},
        "random_forest": {"pred": rf_pred, "score": rf_score},
        "xgboost": {"pred": xgb_pred, "score": xgb_score},
    }

    metrics = {
        name: _metrics(y_test, data["pred"], data["score"])
        for name, data in results.items()
    }

    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    _write_markdown(metrics, metadata, len(y_test))
    _plot_confusion(metrics)
    _plot_roc(y_test, results)
    _plot_importance(rf, xgb)

    print(f"Evaluated on {len(y_test)} held-out sessions. Reports in {REPORTS_DIR}/")
    _print_table(metrics)
    return metrics


def _print_table(metrics: dict) -> None:
    header = f"{'model':<28}{'acc':>7}{'prec':>7}{'rec':>7}{'f1':>7}{'auc':>7}{'FAR':>7}"
    print("\n" + header)
    print("-" * len(header))
    for name, m in metrics.items():
        print(
            f"{MODEL_LABELS[name]:<28}"
            f"{m['accuracy']:>7}{m['precision']:>7}{m['recall']:>7}"
            f"{m['f1']:>7}{m['roc_auc']:>7}{m['false_alarm_rate']:>7}"
        )


def _write_markdown(metrics: dict, metadata: dict, n_test: int) -> None:
    lines = [
        "# Model Evaluation Report",
        "",
        f"Held-out test sessions: **{n_test}**  ",
        f"Primary model: **{metadata.get('primary_model')}**  ",
        f"Default classifier (served): **{metadata.get('default_classifier')}**",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | False-Alarm Rate | Missed-Fraud Rate |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in metrics.items():
        lines.append(
            f"| {MODEL_LABELS[name]} | {m['accuracy']} | {m['precision']} | "
            f"{m['recall']} | {m['f1']} | {m['roc_auc']} | "
            f"{m['false_alarm_rate']} | {m['false_negative_rate']} |"
        )
    lines += [
        "",
        "*False-Alarm Rate* = legitimate sessions wrongly flagged (FPR); lower is better.  ",
        "*Missed-Fraud Rate* = fraudulent sessions that slipped through (FNR); lower is better.",
        "",
        "![Confusion matrices](confusion_matrices.png)",
        "",
        "![ROC curves](roc_curves.png)",
        "",
        "![Feature importance](feature_importance.png)",
        "",
    ]
    (REPORTS_DIR / "evaluation_report.md").write_text("\n".join(lines))


def _plot_confusion(metrics: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, m) in zip(axes, metrics.items()):
        cm = m["confusion_matrix"]
        matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(matrix, cmap="Blues")
        ax.set_title(MODEL_LABELS[name], fontsize=10)
        ax.set_xticks([0, 1], ["legit", "fraud"])
        ax.set_yticks([0, 1], ["legit", "fraud"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black",
                )
    fig.suptitle("Confusion Matrices (held-out test set)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrices.png", dpi=120)
    plt.close(fig)


def _plot_roc(y_test, results: dict) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, data in results.items():
        fpr, tpr, _ = roc_curve(y_test, data["score"])
        auc = roc_auc_score(y_test, data["score"])
        ax.plot(fpr, tpr, label=f"{MODEL_LABELS[name]} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "roc_curves.png", dpi=120)
    plt.close(fig)


def _plot_importance(rf, xgb) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, model, title in (
        (axes[0], rf, "Random Forest"),
        (axes[1], xgb, "XGBoost"),
    ):
        importances = np.asarray(model.feature_importances_)
        order = np.argsort(importances)
        ax.barh(np.array(FEATURE_COLUMNS)[order], importances[order])
        ax.set_title(f"{title} feature importance", fontsize=10)
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "feature_importance.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    evaluate()
