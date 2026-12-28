import numpy as np
import pandas as pd
import pytest

from src.models.inference import (
    InferenceError,
    min_raw_rows,
    prepare_features,
    required_raw_columns,
)


def make_snapshots(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data = {"timestamp": np.arange(n) * 0.1}
    mid = 60000 + rng.normal(0, 1, n).cumsum()
    for column in required_raw_columns()[1:]:
        side, kind, level = column.split("_")
        if kind == "qty":
            data[column] = rng.uniform(0.1, 5.0, n)
        else:
            sign = -1 if side == "bid" else 1
            data[column] = mid + sign * (int(level) * 0.1 + rng.uniform(0, 0.05, n))
    return pd.DataFrame(data)


def test_raw_data_is_normalized():
    features = prepare_features(make_snapshots(min_raw_rows() + 500))
    spread = features["spread"].dropna()
    assert abs(spread.mean()) < 1
    assert spread.abs().max() < 20


def test_processed_data_is_not_normalized_twice():
    processed = pd.DataFrame({"obi_1": [0.5, -0.2]})
    assert prepare_features(processed) is processed


def test_too_few_rows_is_rejected():
    with pytest.raises(InferenceError):
        prepare_features(make_snapshots(10))


def test_missing_columns_are_rejected():
    with pytest.raises(InferenceError):
        prepare_features(pd.DataFrame({"timestamp": [0.0]}))
