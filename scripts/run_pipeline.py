"""
Pipeline orchestrator: runs the full ML lifecycle end-to-end.

Usage:
    python scripts/run_pipeline.py --config config/config.yaml
"""
import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import ingestion, preprocessing, train, evaluate


class Pipeline:
    def __init__(self, config: dict):
        self.config = config
        self._dataset_hash: str | None = None
        self._train_df = None
        self._test_df = None
        self._results: list[dict] = []

    def ingest(self):
        print("\n=== [1/4] Ingestion ===")
        df, self._dataset_hash = ingestion.run(self.config)
        print(f"  Combined dataset: {len(df)} rows, hash={self._dataset_hash[:8]}...")
        return df

    def preprocess(self, df):
        print("\n=== [2/4] Preprocessing ===")
        self._train_df, self._test_df, _, _ = preprocessing.run(df, self.config)
        print(f"  Train: {len(self._train_df)} rows | Test: {len(self._test_df)} rows")

    def train(self):
        print("\n=== [3/4] Training ===")
        self._results = train.run_all(
            self._train_df, self._test_df, self.config, self._dataset_hash
        )

    def evaluate(self) -> str:
        print("\n=== [4/4] Evaluation & Registration ===")
        return evaluate.run(self._results, self.config)

    def run(self) -> str:
        df = self.ingest()
        self.preprocess(df)
        self.train()
        version = self.evaluate()
        print(f"\nPipeline complete. Model v{version} registered → Staging.")
        print("Promote to Production: set stage via MLflow UI or retrain.py")
        print("Inspect runs: mlflow ui  (http://localhost:5000)")
        return version


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full MLOps pipeline")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    Pipeline(load_config(args.config)).run()
