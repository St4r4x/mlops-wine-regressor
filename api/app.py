"""
FastAPI inference service for Wine Quality Regressor.

Loads the Production model from MLflow registry at startup.
Logs every request to a JSONL monitoring file.
"""
import json
import logging
import os
import sys
from datetime import datetime, timezone

import yaml
from fastapi import FastAPI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.schemas import PredictionResponse, WineFeatures
from src.predict import load_production_model, predict

CONFIG_PATH = os.getenv("CONFIG_PATH", "config/config.yaml")

_logger = logging.getLogger(__name__)


def _load_config(path: str = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _log_prediction(features: dict, prediction: float, model_version: str, config: dict) -> None:
    log_path = config["data"]["monitoring_log"]
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    values = [v for v in features.values() if isinstance(v, (int, float))]
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "prediction": prediction,
        "input_stats": {
            "mean": round(sum(values) / len(values), 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
        },
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def create_app(config: dict, model, model_version: str) -> FastAPI:
    app = FastAPI(title="Wine Quality Predictor")

    @app.post("/predict", response_model=PredictionResponse)
    def predict_endpoint(features: WineFeatures) -> PredictionResponse:
        features_dict = features.model_dump()
        prediction = predict(model, features_dict, config)
        prediction = round(prediction, 2)
        _log_prediction(features_dict, prediction, model_version, config)
        return PredictionResponse(prediction=prediction, model_version=model_version)

    return app


def _build_production_app() -> FastAPI:
    """Build the production app by loading the Production model from MLflow."""
    cfg = _load_config()
    mdl, version = load_production_model(cfg)
    return create_app(cfg, mdl, version)


# Module-level app for uvicorn: `uvicorn api.app:app`
# Only instantiated when not running under pytest / test environment
if os.getenv("MLOPS_TESTING") != "1":
    try:
        app = _build_production_app()
    except Exception as e:
        _logger.warning(f"Could not load Production model at import time: {e}")
        app = FastAPI(title="Wine Quality Predictor (no model loaded)")
