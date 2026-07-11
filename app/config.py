"""Service configuration."""

from __future__ import annotations

import os

SERVICE_NAME = "adaptive-fraud-ml-service"
SERVICE_VERSION = "2.0.0"

# Comma-separated list of allowed CORS origins; "*" by default for local dev.
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ML_CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
