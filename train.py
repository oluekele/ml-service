"""Backward-compatible training entrypoint.

The full pipeline lives in :mod:`fraud_ml.train`. This shim keeps ``python
train.py`` working; prefer ``python -m fraud_ml.train`` going forward.
"""

from fraud_ml.train import main

if __name__ == "__main__":
    main()
