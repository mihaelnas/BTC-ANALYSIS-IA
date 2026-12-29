#!/usr/bin/env python3
"""Run the published model on the sample file: python scripts/try_model.py"""

import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
os.environ.setdefault("HF_MODEL_REPO", "Angloma/lob-predictor-btcusdt")

import pandas as pd

from src.models.inference import load_model, predict

model = load_model()
if model is None:
    raise SystemExit("Modèle introuvable : vérifiez la connexion Internet.")

result = predict(pd.read_parquet(root / "examples" / "sample_orderbook.parquet"), model)
print(f"{len(result)} prédictions")
print(result.tail(10).round(3).to_string(index=False))
