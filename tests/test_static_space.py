import pandas as pd

from scripts.publish_static_space import build
from space_static import predict
from src.models import inference
from tests.test_inference import make_snapshots


def test_build_contains_all_files(tmp_path):
    files = build("alice/lob", tmp_path / "space")

    assert "src/features/pipeline.py" in files
    assert all((tmp_path / "space" / name).exists() for name in [*files, "index.html"])


def test_browser_preprocessing_matches_inference():
    data = make_snapshots(800)

    pd.testing.assert_frame_equal(
        predict.prepare_features(data), inference.prepare_features(data)
    )
