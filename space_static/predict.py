"""
Prediction code run in the browser by Pyodide.

It reuses the feature functions of the project, so preprocessing matches training.
"""

import io

import lightgbm as lgb
import pandas as pd

from config.settings import get_settings
from src.features.microstructure import compute_all_features
from src.features.pipeline import rolling_zscore_normalize

CLASS_NAMES = ["DOWN", "NEUTRAL", "UP"]


def read_snapshots(content: bytes, filename: str) -> pd.DataFrame:
    """Read an uploaded CSV or Parquet file."""
    if filename.lower().endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(content))
    return pd.read_csv(io.BytesIO(content))


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute and normalize features from raw order book snapshots."""
    settings = get_settings()
    levels = range(1, settings.collector.n_levels + 1)
    required = ["timestamp"] + [
        f"{side}_{kind}_{level}"
        for level in levels
        for side in ("bid", "ask")
        for kind in ("price", "qty")
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(missing[:5])} ({len(missing)})")

    minimum = max(10, settings.features.rolling_window // 10)
    if len(df) < minimum:
        raise ValueError(f"Au moins {minimum} snapshots sont nécessaires (reçu : {len(df)}).")

    raw = df.sort_values("timestamp").reset_index(drop=True)
    features = compute_all_features(
        raw,
        n_levels=settings.collector.n_levels,
        obi_levels=settings.features.obi_levels,
    )
    return rolling_zscore_normalize(features, window=settings.features.rolling_window)


def predict(content: bytes, filename: str, model_text: str) -> pd.DataFrame:
    """Return class probabilities for each usable snapshot."""
    booster = lgb.Booster(model_str=model_text)
    features = prepare_features(read_snapshots(content, filename))
    X = features[booster.feature_name()].dropna()
    if X.empty:
        raise ValueError("Aucun échantillon valide après le prétraitement.")

    result = pd.DataFrame(booster.predict(X), columns=CLASS_NAMES)
    result.insert(0, "label", result[CLASS_NAMES].idxmax(axis=1))
    result.insert(0, "timestamp", features.loc[X.index, "timestamp"].to_numpy())
    return result
