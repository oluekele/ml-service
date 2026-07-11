"""FastAPI serving layer for the adaptive fraud-detection ML service.

Endpoints
---------
* ``GET  /``         - service banner.
* ``GET  /health``   - liveness + whether models are loaded.
* ``GET  /models``   - metadata about the trained ensemble.
* ``GET  /metrics``  - the latest evaluation metrics (if evaluation was run).
* ``POST /predict``  - score a feature vector (backward-compatible response).

Run locally:
    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from fraud_ml.artifacts import METADATA_PATH, REPORTS_DIR
from fraud_ml.features import FEATURE_COLUMNS, FEATURE_DESCRIPTIONS

from .config import CORS_ORIGINS, SERVICE_NAME, SERVICE_VERSION
from .registry import registry
from .schemas import FeatureVector, PredictionResponse

app = FastAPI(
    title="Adaptive Fraud Detection ML Service",
    description=(
        "Behavioral-biometrics fraud detection using an Isolation Forest "
        "(primary anomaly detector) alongside Random Forest and XGBoost "
        "classifiers, exposed through a risk-based decision API."
    ),
    version=SERVICE_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _load_models() -> None:
    # Best-effort: the service still starts (for /health) even if artefacts are
    # missing, so operators get a clear error from /predict instead of a crash.
    try:
        registry.load()
    except Exception as exc:  # noqa: BLE001
        app.state.load_error = str(exc)
    else:
        app.state.load_error = None


@app.get("/")
def root() -> dict:
    return {
        "service": SERVICE_NAME,
        "version": SERVICE_VERSION,
        "docs": "/docs",
        "models_loaded": registry.ready,
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if registry.ready else "degraded",
        "models_loaded": registry.ready,
        "load_error": getattr(app.state, "load_error", None),
    }


@app.get("/models")
def models() -> dict:
    if not METADATA_PATH.exists():
        raise HTTPException(status_code=503, detail="Models have not been trained yet.")
    metadata = registry.metadata or json.loads(METADATA_PATH.read_text())
    return {
        "metadata": metadata,
        "features": [
            {"name": name, "description": FEATURE_DESCRIPTIONS[name]}
            for name in FEATURE_COLUMNS
        ],
    }


@app.get("/metrics")
def metrics() -> dict:
    path = REPORTS_DIR / "metrics.json"
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail="No evaluation metrics found. Run `python -m fraud_ml.evaluate`.",
        )
    return json.loads(path.read_text())


@app.post("/predict", response_model=PredictionResponse)
def predict(vector: FeatureVector) -> PredictionResponse:
    if not registry.ready:
        raise HTTPException(
            status_code=503,
            detail=(
                "Models are not loaded. Train them with `python -m fraud_ml.train`. "
                f"Load error: {getattr(app.state, 'load_error', None)}"
            ),
        )
    result = registry.predict(vector.model_dump())
    return PredictionResponse(**result)
