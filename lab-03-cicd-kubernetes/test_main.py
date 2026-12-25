import pytest
from fastapi.testclient import TestClient
from main import app, example


@pytest.fixture
def test_client():
    with TestClient(app) as client:
        yield client


def test_predict_success(test_client):
    reply = test_client.post("/v1/predict", json=example)
    assert reply.status_code == 200
    assert reply.json()["model_status"] == "ready"
    assert reply.json()["score"] == pytest.approx(-1.9996271133422852, abs=1e-6)


@pytest.mark.parametrize("change", [
    {"category_id": -1}, {"category_id": "15"},
    {"features": [0] * 62}, {"features": [0] * 64},
    {"features": None}, {"unexpected": True},
])
def test_predict_validation_error(test_client, change):
    r = test_client.post("/v1/predict", json=example | change)
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"][0] == "body"


def test_required(test_client):
    r = test_client.post("/v1/predict", json={})
    assert r.status_code == 422
    assert len(r.json()["detail"]) == 2
