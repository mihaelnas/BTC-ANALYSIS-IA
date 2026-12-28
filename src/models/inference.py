"""
Inference shared by the Gradio app and the REST API.

Applies exactly the same preparation as the training pipeline:
microstructure features, then causal rolling z-score normalization.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from config.settings import MODELS_DIR, get_settings
from src.features.microstructure import compute_all_features
from src.features.pipeline import rolling_zscore_normalize
from src.models.gradient_boosting import LightGBMModel

CLASS_NAMES = ("DOWN", "NEUTRAL", "UP")


class InferenceError(ValueError):
    """Input data cannot be used for prediction."""


def model_path() -> Path:
    """Model file location, overridable with the MODEL_PATH environment variable."""
    return Path(os.getenv("MODEL_PATH", MODELS_DIR / "lgbm_model.txt"))


def load_model(path: str | Path | None = None) -> LightGBMModel | None:
    """Return the trained model, or None if the file does not exist."""
    path = Path(path) if path else model_path()
    if not path.exists():
        return None
    return LightGBMModel().load(path)


def min_raw_rows() -> int:
    """Number of snapshots needed before the first normalized row exists."""
    return max(10, get_settings().features.rolling_window // 10)


def required_raw_columns() -> list[str]:
    """Columns expected in raw order book snapshots."""
    columns = ["timestamp"]
    for level in range(1, get_settings().collector.n_levels + 1):
        columns += [f"{side}_{kind}_{level}" for side in ("bid", "ask") for kind in ("price", "qty")]
    return columns


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn an input frame into model-ready features.

    A frame containing "obi_1" is treated as the output of the training
    pipeline (already normalized). Otherwise it must hold raw snapshots.
    """
    if "obi_1" in df.columns:
        return df

    missing = [c for c in required_raw_columns() if c not in df.columns]
    if missing:
        raise InferenceError(f"Colonnes manquantes : {', '.join(missing[:5])} ({len(missing)})")
    if len(df) < min_raw_rows():
        raise InferenceError(
            f"Au moins {min_raw_rows()} snapshots sont nécessaires (reçu : {len(df)})."
        )

    settings = get_settings()
    raw = df.sort_values("timestamp").reset_index(drop=True)
    features = compute_all_features(
        raw,
        n_levels=settings.collector.n_levels,
        obi_levels=settings.features.obi_levels,
    )
    return rolling_zscore_normalize(features, window=settings.features.rolling_window)


def predict(df: pd.DataFrame, model: LightGBMModel) -> pd.DataFrame:
    """Return one row of class probabilities per usable snapshot."""
    features = prepare_features(df)
    names = model._booster.feature_name()

    missing = [c for c in names if c not in features.columns]
    if missing:
        raise InferenceError(f"Features manquantes : {', '.join(missing[:5])}")

    X = features[names].dropna()
    if X.empty:
        raise InferenceError("Aucun échantillon valide après le prétraitement.")

    result = pd.DataFrame(model.predict_proba(X), columns=list(CLASS_NAMES), index=X.index)
    result["label"] = result[list(CLASS_NAMES)].idxmax(axis=1)
    if "timestamp" in features.columns and "obi_1" not in df.columns:
        # Raw input: keep the real timestamps (they are never normalized).
        result["timestamp"] = features.loc[X.index, "timestamp"]
    elif "timestamp" in df.columns:
        result["timestamp"] = df.loc[X.index, "timestamp"]
    return result
