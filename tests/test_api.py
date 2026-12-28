import pytest
from fastapi.testclient import TestClient

from src.api import server


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "absent.txt"))
    monkeypatch.delenv("HF_MODEL_REPO", raising=False)
    server._cached_model.cache_clear()
    yield TestClient(server.app)
    server._cached_model.cache_clear()


def test_health_without_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is False


def test_predict_without_model(client):
    response = client.post("/predict", json={"snapshots": [{"timestamp": 0.0}]})
    assert response.status_code == 503


def test_empty_request_is_rejected(client):
    assert client.post("/predict", json={"snapshots": []}).status_code == 422
