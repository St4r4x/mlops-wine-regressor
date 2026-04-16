"""
Retraining script: run the full pipeline on new data and auto-promote if RMSE improves.

Usage:
    python scripts/retrain.py --data data/raw/new_batch.csv --config config/config.yaml
"""
import argparse
import os
import shutil
import sys

import yaml
from mlflow.tracking import MlflowClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_pipeline import Pipeline, load_config


def _get_production_rmse(config: dict) -> float | None:
    """Get the RMSE metric of the current Production model, or None if no Production version exists."""
    client = MlflowClient(tracking_uri=config["mlflow"]["tracking_uri"])
    registry_name = config["mlflow"]["registry_name"]
    try:
        versions = client.get_latest_versions(registry_name, stages=["Production"])
        if not versions:
            return None
        run = client.get_run(versions[0].run_id)
        return float(run.data.metrics.get("rmse", float("inf")))
    except Exception as e:
        print(f"Warning: Could not fetch Production model metrics: {e}")
        return None


def _promote_to_production(config: dict, version: str) -> None:
    """Transition a model version to Production, archiving any existing Production versions."""
    client = MlflowClient(tracking_uri=config["mlflow"]["tracking_uri"])
    registry_name = config["mlflow"]["registry_name"]

    # Archive current Production model(s)
    try:
        for v in client.get_latest_versions(registry_name, stages=["Production"]):
            client.transition_model_version_stage(
                name=registry_name, version=v.version, stage="Archived"
            )
    except Exception as e:
        print(f"Warning: Could not archive existing Production versions: {e}")

    client.transition_model_version_stage(
        name=registry_name, version=version, stage="Production"
    )
    print(f"Promoted v{version} to Production.")


def run(new_data_path: str, config: dict) -> None:
    """Load new data, run full pipeline, and promote if RMSE improves."""
    # Replace combined.csv with new data
    raw_dir = config["data"]["raw_dir"]
    dest = os.path.join(raw_dir, config["data"]["combined_filename"])

    # Only copy if source and destination are different files
    if os.path.abspath(new_data_path) != os.path.abspath(dest):
        shutil.copy(new_data_path, dest)

    dest_size = os.path.getsize(dest)
    print(f"Loaded new data from {new_data_path} ({dest_size:,} bytes)")

    # Get current Production RMSE
    prod_rmse = _get_production_rmse(config)
    print(f"Current Production RMSE: {prod_rmse if prod_rmse is not None else 'None (no Production version yet)'}")

    # Run full pipeline
    pipeline = Pipeline(config)
    df = pipeline.ingest()
    pipeline.preprocess(df)
    pipeline.train()
    version = pipeline.evaluate()

    # Get new model RMSE
    new_rmse = min(r["metrics"]["rmse"] for r in pipeline._results)
    print(f"\nNew model RMSE: {new_rmse:.4f}")

    # Promotion decision
    if prod_rmse is None or new_rmse < prod_rmse:
        _promote_to_production(config, version)
        print(f"✓ Success: new model v{version} is now in Production")
    else:
        print(
            f"✗ New RMSE ({new_rmse:.4f}) did not beat Production ({prod_rmse:.4f}). "
            "Keeping current Production model."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrain and auto-promote if RMSE improves")
    parser.add_argument("--data", required=True, help="Path to new combined CSV")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    run(args.data, load_config(args.config))
