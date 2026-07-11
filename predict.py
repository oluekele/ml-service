"""Backward-compatible entrypoint.

The FastAPI app now lives in :mod:`app.main`. This shim keeps existing run/deploy
commands working, e.g. ``uvicorn predict:app``.
"""

from app.main import app  # noqa: F401
