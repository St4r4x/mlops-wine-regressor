"""
Predict module: load Production model from MLflow registry and run inference.
"""
import pandas as pd
import mlflow.sklearn
from mlflow.tracking import MlflowClient


def load_production_model(config: dict) -> tuple:
    """Returns (model, version_string). Raises RuntimeError if no Production model exists."""
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    registry_name = config["mlflow"]["registry_name"]

    client = MlflowClient(tracking_uri=config["mlflow"]["tracking_uri"])
    versions = client.get_latest_versions(registry_name, stages=["Production"])
    if not versions:
        raise RuntimeError(
            f"No model in 'Production' stage for '{registry_name}'. "
            "Run the pipeline and promote a model first."
        )

    version = versions[0].version
    model_uri = f"models:/{registry_name}/Production"
    model = mlflow.sklearn.load_model(model_uri)
    return model, str(version)


def predict(model, features: dict, config: dict) -> float:
    feature_names = config["model"]["features"]
    X = pd.DataFrame([features])[feature_names]
    return float(model.predict(X)[0])
