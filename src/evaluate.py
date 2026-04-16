"""
Evaluation module: select best model by RMSE and register it to MLflow Model Registry.
"""
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient


def select_best(results: list[dict]) -> dict:
    if not results:
        raise ValueError("results list is empty")
    return min(results, key=lambda r: r["metrics"]["rmse"])


def register_best(best: dict, config: dict) -> str:
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    registry_name = config["mlflow"]["registry_name"]

    model_uri = f"runs:/{best['run_id']}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=registry_name)

    client = MlflowClient(tracking_uri=config["mlflow"]["tracking_uri"])
    client.transition_model_version_stage(
        name=registry_name,
        version=mv.version,
        stage="Staging",
    )

    print(
        f"Registered '{best['run_name']}' as '{registry_name}' v{mv.version} → Staging"
        f"  (RMSE={best['metrics']['rmse']:.4f})"
    )
    return mv.version


def run(results: list[dict], config: dict) -> str:
    best = select_best(results)
    return register_best(best, config)
