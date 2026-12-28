"""
REST API of the LOB Predictor.

Run with:  uvicorn src.api.server:app --port 8000
Interactive documentation: http://localhost:8000/docs
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.gradient_boosting import LightGBMModel
from src.models.inference import CLASS_NAMES, InferenceError, load_model, min_raw_rows, predict

app = FastAPI(title="LOB Predictor — BTCUSDT", version="1.0.0")


class PredictRequest(BaseModel):
    snapshots: list[dict[str, float]] = Field(
        min_length=1,
        max_length=20_000,
        description="Raw order book snapshots, oldest first (timestamp, bid/ask price and qty).",
    )
    limit: int = Field(default=1, ge=1, le=1000, description="Number of latest predictions.")


class Prediction(BaseModel):
    timestamp: float | None
    label: str
    probabilities: dict[str, float]


class PredictResponse(BaseModel):
    n_predictions: int
    predictions: list[Prediction]


@lru_cache(maxsize=1)
def _cached_model() -> LightGBMModel:
    model = load_model()
    if model is None:
        # Raising keeps the missing model out of the cache.
        raise FileNotFoundError("model")
    return model


def get_model() -> LightGBMModel:
    try:
        return _cached_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Modèle indisponible.") from exc


@app.get("/health")
def health() -> dict[str, object]:
    try:
        _cached_model()
        loaded = True
    except FileNotFoundError:
        loaded = False
    return {"status": "ok", "model_loaded": loaded, "min_snapshots": min_raw_rows()}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(request: PredictRequest) -> PredictResponse:
    model = get_model()
    try:
        result = predict(pd.DataFrame(request.snapshots), model)
    except InferenceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    latest = result.tail(request.limit)
    return PredictResponse(
        n_predictions=len(result),
        predictions=[
            Prediction(
                timestamp=row.get("timestamp"),
                label=row["label"],
                probabilities={name: float(row[name]) for name in CLASS_NAMES},
            )
            for row in latest.to_dict("records")
        ],
    )
