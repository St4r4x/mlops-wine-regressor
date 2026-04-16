import json
import os
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

VALID_PAYLOAD = {
    "fixed_acidity": 7.4,
    "volatile_acidity": 0.70,
    "citric_acid": 0.0,
    "residual_sugar": 1.9,
    "chlorides": 0.076,
    "free_sulfur_dioxide": 11.0,
    "total_sulfur_dioxide": 34.0,
    "density": 0.9978,
    "pH": 3.51,
    "sulphates": 0.56,
    "alcohol": 9.4,
    "wine_type": 0,
}

FEATURES = list(VALID_PAYLOAD.keys())


@pytest.fixture
def client(tmp_path):
    mock_model = MagicMock()
    mock_model.predict.return_value = [5.8]

    mock_config = {
        "data": {
            "monitoring_log": str(tmp_path / "monitoring" / "predictions.log"),
        },
        "model": {"features": FEATURES},
        "mlflow": {
            "tracking_uri": str(tmp_path / "mlruns"),
            "registry_name": "wine-quality-regressor",
        },
    }

    with patch("api.app.load_production_model", return_value=(mock_model, "2")), \
         patch("api.app._load_config", return_value=mock_config):
        from api.app import create_app
        app = create_app(mock_config, mock_model, "2")
        yield TestClient(app)


def test_predict_returns_200(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200


def test_predict_response_has_expected_fields(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    data = response.json()
    assert "prediction" in data
    assert "model_version" in data
    assert data["model_version"] == "2"


def test_predict_returns_422_on_missing_field(client):
    bad = {k: v for k, v in VALID_PAYLOAD.items() if k != "alcohol"}
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_returns_422_on_invalid_wine_type(client):
    bad = {**VALID_PAYLOAD, "wine_type": 99}
    assert client.post("/predict", json=bad).status_code == 422


def test_monitoring_log_written(client, tmp_path):
    client.post("/predict", json=VALID_PAYLOAD)
    log_path = tmp_path / "monitoring" / "predictions.log"
    assert log_path.exists()
    entry = json.loads(log_path.read_text().strip())
    assert "prediction" in entry
    assert "timestamp" in entry
    assert "model_version" in entry
