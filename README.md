# Adaptive Fraud Detection — ML Service

The intelligence layer of the framework. It trains and serves three models over
a shared 14-feature behavioral-biometrics vector and turns their output into a
risk-based authentication decision.

| Model | Role | Training signal |
|---|---|---|
| **Isolation Forest** | Primary anomaly detector | Unsupervised, fit on *legitimate* sessions only |
| **Random Forest** | Supervised baseline | Labelled legitimate/fraud |
| **XGBoost** | Supervised (served classifier) | Labelled legitimate/fraud |

The served classifier produces a fraud probability; the Isolation Forest
produces an independent anomaly score. `fraud_ml/risk.py` fuses them into a
`risk_score` (0–100), a `risk_level`, and an adaptive `decision`
(`allow` / `challenge` / `block`).

## Layout

```
ml-service/
├── fraud_ml/            # ML library (single source of truth)
│   ├── features.py      # canonical 14-feature contract
│   ├── data.py          # synthetic human-vs-attacker data generator
│   ├── train.py         # trains + persists all three models
│   ├── evaluate.py      # comparative metrics + plots
│   ├── risk.py          # risk score + adaptive decision mapping
│   └── artifacts.py     # paths + (de)serialisation
├── app/                 # FastAPI serving layer
│   ├── main.py          # endpoints
│   ├── registry.py      # loads artefacts, fuses models
│   └── schemas.py       # request/response models
├── models/              # trained artefacts (.joblib) + metadata.json
├── reports/             # metrics.json, evaluation_report.md, PNG charts
├── data/                # generated synthetic_dataset.csv
├── tests/               # pytest suite
├── predict.py           # compat shim -> app.main:app
└── train.py             # compat shim -> fraud_ml.train
```

## Quick start

```bash
cd ml-service
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) generate synthetic data + train all three models
python -m fraud_ml.train                 # --samples 4000 --fraud-ratio 0.4 --seed 42

# 2) comparative evaluation (writes reports/)
python -m fraud_ml.evaluate

# 3) serve
uvicorn app.main:app --reload --port 8000
```

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness + whether models are loaded |
| `GET` | `/models` | Ensemble metadata + feature descriptions |
| `GET` | `/metrics` | Latest evaluation metrics |
| `POST` | `/predict` | Score a feature vector |

`POST /predict` request body is the 14-feature vector; response (backward
compatible with the NestJS backend, plus risk fields):

```json
{
  "prediction": "fraud",
  "confidence": 0.94,
  "probabilities": { "legitimate": 0.06, "fraud": 0.94 },
  "risk_score": 88.4,
  "risk_level": "critical",
  "decision": "block",
  "anomaly_score": 0.79,
  "fraud_probability": 0.94,
  "models": {
    "isolation_forest": { "fraud_probability": 0.79, "prediction": "fraud" },
    "random_forest":   { "fraud_probability": 0.91, "prediction": "fraud" },
    "xgboost":         { "fraud_probability": 0.94, "prediction": "fraud" }
  },
  "served_by": "xgboost"
}
```

The backend points at this service through the `ML_SERVICE_URL` environment
variable (defaults to a hosted instance; set it to `http://localhost:8000`
locally).

## Reproducibility

Everything is seeded (`--seed`, default `42`). The trainer and evaluator build
the **same** stratified train/test split, so `reports/metrics.json` reflects
performance on sessions the models never saw. Regenerate the whole thing with
`python -m fraud_ml.train && python -m fraud_ml.evaluate`.
