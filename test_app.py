
import pytest
from unittest.mock import patch
from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_home(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json["status"] == "running"


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json["status"] == "healthy"


@patch("app.analyzer.predict")
def test_predict_single_text(mock_predict, client):
    mock_predict.return_value = {
        "text": "I love this product",
        "sentiment": "positive",
        "confidence": 0.99
    }

    response = client.post(
        "/predict",
        json={"text": "I love this product"}
    )

    assert response.status_code == 200
    assert response.json["predictions"][0]["sentiment"] == "positive"


@patch("app.analyzer.predict")
def test_predict_multiple_texts(mock_predict, client):
    mock_predict.side_effect = [
        {
            "text": "I love this product",
            "sentiment": "positive",
            "confidence": 0.99
        },
        {
            "text": "I hate this product",
            "sentiment": "negative",
            "confidence": 0.98
        }
    ]

    response = client.post(
        "/predict",
        json={"text": ["I love this product", "I hate this product"]}
    )

    assert response.status_code == 200
    assert len(response.json["predictions"]) == 2


def test_predict_missing_text(client):
    response = client.post("/predict", json={})
    assert response.status_code == 400


def test_predict_invalid_type(client):
    response = client.post("/predict", json={"text": 123})
    assert response.status_code == 400


def test_predict_empty_list(client):
    response = client.post("/predict", json={"text": []})
    assert response.status_code == 400
