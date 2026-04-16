# MLOps Wine Quality Regressor — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a production-style MLOps pipeline that ingests UCI Wine Quality data, trains 3 models with MLflow tracking, registers the best model, and serves predictions via FastAPI.

**Architecture:** Config-driven `Pipeline` class in `scripts/run_pipeline.py` orchestrates five modules (`ingestion → preprocessing → train → evaluate → register`). Each module is independently importable and tested. The FastAPI app loads the Production model from MLflow registry at startup and logs every request to a JSONL monitoring file.

**Tech Stack:** Python 3.10+, scikit-learn, LightGBM, MLflow (file-based), FastAPI, uvicorn, pydantic v2, pyarrow, pytest

---

## File Map

| File | Responsibility |
|---|---|
| `config/config.yaml` | All paths, URLs, hyperparams, MLflow settings — single source of truth |
| `src/ingestion.py` | Download + merge red/white CSVs, rename columns, validate schema, write combined.csv, return md5 hash |
| `src/preprocessing.py` | Drop dupes, fill medians, StandardScaler, stratified split, write train/test parquet + scaler pickle |
| `src/train.py` | Train Ridge / RF / LightGBM, log params+metrics+artifacts to MLflow, return results list |
| `src/evaluate.py` | Select best by RMSE, register to MLflow Model Registry, transition to Staging |
| `src/predict.py` | Load Production model + version from MLflow registry, run inference |
| `api/schemas.py` | Pydantic v2 `WineFeatures` input model and `PredictionResponse` output model |
| `api/app.py` | FastAPI app with lifespan model loading, `POST /predict`, JSONL monitoring logger |
| `scripts/run_pipeline.py` | `Pipeline` class + `__main__` entry point |
| `scripts/retrain.py` | Load new data, run pipeline, compare RMSE, auto-promote if better |
| `tests/test_ingestion.py` | Unit tests for schema validation, md5, column rename |
| `tests/test_preprocessing.py` | Unit tests for split sizes, scaler normalization, file output |
| `tests/test_train.py` | Unit tests for metric computation, MLflow run creation |
| `tests/test_evaluate.py` | Unit tests for best-model selection |
| `tests/test_api.py` | Integration tests for `POST /predict` with mocked model |
| `requirements.txt` | All Python dependencies pinned to major version |
| `Dockerfile` | Container for running the FastAPI service |
| `docs/architecture.md` | System diagram + component descriptions |
| `docs/decisions/ADR-001-model-choice.md` | Decision record for lightweight models |
| `README.md` | Setup, usage, one-command pipeline run |

---

## Task 1: Project Scaffold

**Files:**
- Create: `config/config.yaml`
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `src/__init__.py`, `api/__init__.py`, `tests/__init__.py`

- [ ] **Step 1: Create directory structure**

```bash
cd /home/st4r4x/Projects/mlops-project
mkdir -p data/raw data/processed data/monitoring
mkdir -p src api scripts config tests docs/decisions docs/superpowers/plans docs/superpowers/specs
touch src/__init__.py api/__init__.py tests/__init__.py
```

Expected: no errors, directories exist.

- [ ] **Step 2: Write `config/config.yaml`**

```yaml
data:
  raw_dir: data/raw
  processed_dir: data/processed
  red_url: https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv
  white_url: https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv
  combined_filename: combined.csv
  monitoring_log: data/monitoring/predictions.log

model:
  seed: 42
  val_split: 0.2
  features:
    - fixed_acidity
    - volatile_acidity
    - citric_acid
    - residual_sugar
    - chlorides
    - free_sulfur_dioxide
    - total_sulfur_dioxide
    - density
    - pH
    - sulphates
    - alcohol
    - wine_type
  target: quality

mlflow:
  tracking_uri: mlruns
  experiment_name: wine_quality_baseline
  registry_name: wine-quality-regressor

api:
  host: 0.0.0.0
  port: 8000
```

- [ ] **Step 3: Write `requirements.txt`**

```
pandas>=2.0,<3.0
scikit-learn>=1.3,<2.0
lightgbm>=4.0,<5.0
mlflow>=2.10,<3.0
fastapi>=0.110,<1.0
uvicorn>=0.29,<1.0
pydantic>=2.0,<3.0
pyarrow>=14.0,<16.0
pyyaml>=6.0,<7.0
pytest>=8.0,<9.0
httpx>=0.27,<1.0
```

- [ ] **Step 4: Write `.gitignore`**

```
data/raw/
data/processed/
data/monitoring/
mlruns/
outputs/
__pycache__/
*.pyc
.env
*.egg-info/
dist/
.pytest_cache/
```

- [ ] **Step 5: Install dependencies**

```bash
pip install -r requirements.txt
```

Expected: all packages install without errors.

- [ ] **Step 6: Commit**

```bash
git add config/ requirements.txt .gitignore src/__init__.py api/__init__.py tests/__init__.py
git commit -m "feat: project scaffold — config, requirements, directory structure"
```

---

## Task 2: Ingestion Module (TDD)

**Files:**
- Create: `src/ingestion.py`
- Create: `tests/test_ingestion.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_ingestion.py`:

```python
import hashlib
import os

import pandas as pd
import pytest

from src.ingestion import _validate_schema, md5_hash, EXPECTED_RAW_COLUMNS


def _make_valid_df():
    return pd.DataFrame({col: [1.0, 2.0] for col in EXPECTED_RAW_COLUMNS})


def test_validate_schema_passes_with_correct_columns():
    _validate_schema(_make_valid_df(), "red")  # must not raise


def test_validate_schema_raises_on_missing_column():
    bad = _make_valid_df().drop(columns=["pH"])
    with pytest.raises(ValueError, match="missing columns"):
        _validate_schema(bad, "red")


def test_md5_hash_is_deterministic(tmp_path):
    f = tmp_path / "test.csv"
    f.write_text("a,b\n1,2\n")
    assert md5_hash(str(f)) == md5_hash(str(f))
    assert len(md5_hash(str(f))) == 32


def test_md5_hash_changes_with_content(tmp_path):
    f1 = tmp_path / "f1.csv"
    f2 = tmp_path / "f2.csv"
    f1.write_text("a,b\n1,2\n")
    f2.write_text("a,b\n3,4\n")
    assert md5_hash(str(f1)) != md5_hash(str(f2))
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /home/st4r4x/Projects/mlops-project
pytest tests/test_ingestion.py -v
```

Expected: `ImportError` or `ModuleNotFoundError` — `src.ingestion` does not exist yet.

- [ ] **Step 3: Write `src/ingestion.py`**

```python
"""
Ingestion module: download, merge, validate, and hash the UCI Wine Quality dataset.
"""
import hashlib
import os
import urllib.request

import pandas as pd
import yaml

EXPECTED_RAW_COLUMNS = {
    "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar",
    "chlorides", "free_sulfur_dioxide", "total_sulfur_dioxide", "density",
    "pH", "sulphates", "alcohol", "quality",
}


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _download_if_missing(url: str, dest_path: str) -> None:
    if not os.path.exists(dest_path):
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        urllib.request.urlretrieve(url, dest_path)


def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize UCI column names: strip whitespace, replace spaces with underscores."""
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    return df


def _validate_schema(df: pd.DataFrame, name: str) -> None:
    actual = set(df.columns)
    missing = EXPECTED_RAW_COLUMNS - actual
    if missing:
        raise ValueError(f"{name} wine CSV missing columns: {missing}")


def load_raw(config: dict) -> pd.DataFrame:
    raw_dir = config["data"]["raw_dir"]
    red_path = os.path.join(raw_dir, "winequality-red.csv")
    white_path = os.path.join(raw_dir, "winequality-white.csv")

    _download_if_missing(config["data"]["red_url"], red_path)
    _download_if_missing(config["data"]["white_url"], white_path)

    red = _rename_columns(pd.read_csv(red_path, sep=";"))
    white = _rename_columns(pd.read_csv(white_path, sep=";"))

    _validate_schema(red, "red")
    _validate_schema(white, "white")

    red["wine_type"] = 0
    white["wine_type"] = 1

    return pd.concat([red, white], ignore_index=True)


def save_combined(df: pd.DataFrame, config: dict) -> str:
    raw_dir = config["data"]["raw_dir"]
    os.makedirs(raw_dir, exist_ok=True)
    out_path = os.path.join(raw_dir, config["data"]["combined_filename"])
    df.to_csv(out_path, index=False)
    return out_path


def md5_hash(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def run(config: dict) -> tuple[pd.DataFrame, str]:
    df = load_raw(config)
    path = save_combined(df, config)
    return df, md5_hash(path)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_ingestion.py -v
```

Expected: 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ingestion.py tests/test_ingestion.py
git commit -m "feat: ingestion module — download, validate, merge wine CSVs"
```

---

## Task 3: Preprocessing Module (TDD)

**Files:**
- Create: `src/preprocessing.py`
- Create: `tests/test_preprocessing.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_preprocessing.py`:

```python
import os

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import preprocess, save_splits


@pytest.fixture
def config(tmp_path):
    return {
        "data": {"processed_dir": str(tmp_path / "processed")},
        "model": {
            "features": [
                "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar",
                "chlorides", "free_sulfur_dioxide", "total_sulfur_dioxide", "density",
                "pH", "sulphates", "alcohol", "wine_type",
            ],
            "target": "quality",
            "seed": 42,
            "val_split": 0.2,
        },
    }


@pytest.fixture
def sample_df(config):
    rng = np.random.default_rng(0)
    n = 200
    features = config["model"]["features"]
    df = pd.DataFrame({f: rng.uniform(0, 10, n) for f in features})
    df["wine_type"] = rng.integers(0, 2, n)
    # quality bins: low(3-5), medium(6-7), high(8-9) — need at least 1 of each for stratify
    df["quality"] = np.concatenate([
        rng.uniform(3, 5.5, 60),   # low
        rng.uniform(5.5, 7.5, 100),  # medium
        rng.uniform(7.5, 9, 40),   # high
    ])
    return df


def test_preprocess_split_sizes(sample_df, config):
    train, test, _ = preprocess(sample_df, config)
    total = len(sample_df.drop_duplicates())
    assert len(train) + len(test) == total
    assert abs(len(test) / total - 0.2) < 0.05


def test_preprocess_features_are_scaled(sample_df, config):
    train, _, _ = preprocess(sample_df, config)
    features = config["model"]["features"]
    means = train[features].mean()
    stds = train[features].std()
    assert all(abs(means) < 1.0), f"Means not near zero: {means}"
    assert all(abs(stds - 1.0) < 0.5), f"Stds not near 1: {stds}"


def test_preprocess_no_missing_values(sample_df, config):
    # Introduce some NaN values
    sample_df.loc[0:5, "fixed_acidity"] = float("nan")
    train, test, _ = preprocess(sample_df, config)
    assert not train.isnull().any().any()
    assert not test.isnull().any().any()


def test_save_splits_creates_files(sample_df, config):
    train, test, scaler = preprocess(sample_df, config)
    paths = save_splits(train, test, scaler, config)
    assert os.path.exists(paths["train"])
    assert os.path.exists(paths["test"])
    assert os.path.exists(paths["scaler"])
    # verify parquet is readable
    loaded = pd.read_parquet(paths["train"])
    assert len(loaded) == len(train)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_preprocessing.py -v
```

Expected: `ImportError` — `src.preprocessing` does not exist yet.

- [ ] **Step 3: Write `src/preprocessing.py`**

```python
"""
Preprocessing module: clean, scale, and split the combined wine dataset.
"""
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    features = config["model"]["features"]
    target = config["model"]["target"]
    seed = config["model"]["seed"]
    val_split = config["model"]["val_split"]

    df = df.drop_duplicates().copy()

    # Fill missing with column median (numeric features only)
    for col in features:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Stratify on binned quality so both splits have all quality tiers
    bins = [0, 5.5, 7.5, 10]
    labels = ["low", "medium", "high"]
    df["_quality_bin"] = pd.cut(df[target], bins=bins, labels=labels)

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=val_split,
        random_state=seed,
        stratify=df["_quality_bin"],
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=features, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=features, index=X_test.index)

    train = X_train_scaled.copy()
    train[target] = y_train.values
    test = X_test_scaled.copy()
    test[target] = y_test.values

    return train, test, scaler


def save_splits(train: pd.DataFrame, test: pd.DataFrame, scaler: StandardScaler, config: dict) -> dict:
    processed_dir = config["data"]["processed_dir"]
    os.makedirs(processed_dir, exist_ok=True)

    train_path = os.path.join(processed_dir, "train.parquet")
    test_path = os.path.join(processed_dir, "test.parquet")
    scaler_path = os.path.join(processed_dir, "scaler.pkl")

    train.to_parquet(train_path, index=False)
    test.to_parquet(test_path, index=False)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    return {"train": train_path, "test": test_path, "scaler": scaler_path}


def run(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler, dict]:
    train, test, scaler = preprocess(df, config)
    paths = save_splits(train, test, scaler, config)
    return train, test, scaler, paths
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_preprocessing.py -v
```

Expected: 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/preprocessing.py tests/test_preprocessing.py
git commit -m "feat: preprocessing module — impute, scale, stratified split"
```

---

## Task 4: Training Module (TDD)

**Files:**
- Create: `src/train.py`
- Create: `tests/test_train.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_train.py`:

```python
import numpy as np
import pandas as pd
import pytest
import mlflow

from src.train import compute_metrics, MODELS


@pytest.fixture(autouse=True)
def mlflow_tmp(tmp_path):
    mlflow.set_tracking_uri(str(tmp_path / "mlruns"))
    mlflow.set_experiment("test_exp")
    yield


@pytest.fixture
def config(tmp_path):
    return {
        "model": {
            "features": ["f1", "f2", "f3"],
            "target": "quality",
            "seed": 42,
        },
        "mlflow": {
            "tracking_uri": str(tmp_path / "mlruns"),
            "experiment_name": "test_exp",
        },
    }


@pytest.fixture
def small_data():
    rng = np.random.default_rng(0)
    n = 100
    df = pd.DataFrame({
        "f1": rng.random(n),
        "f2": rng.random(n),
        "f3": rng.random(n),
        "quality": rng.uniform(3, 9, n),
    })
    return df.iloc[:80], df.iloc[80:]


def test_compute_metrics_perfect_prediction():
    y = np.array([5.0, 6.0, 7.0])
    m = compute_metrics(y, y)
    assert m["rmse"] == pytest.approx(0.0, abs=1e-9)
    assert m["mae"] == pytest.approx(0.0, abs=1e-9)
    assert m["r2"] == pytest.approx(1.0, abs=1e-9)


def test_compute_metrics_keys():
    y_true = np.array([5.0, 6.0, 7.0])
    y_pred = np.array([5.1, 5.9, 7.2])
    assert set(compute_metrics(y_true, y_pred).keys()) == {"rmse", "mae", "r2"}


def test_all_model_keys_defined():
    assert set(MODELS.keys()) == {"lr_baseline", "rf_100_trees", "lgbm_default"}


def test_models_are_callable():
    for name, fn in MODELS.items():
        model = fn(42)
        assert hasattr(model, "fit"), f"{name} model has no .fit()"
        assert hasattr(model, "predict"), f"{name} model has no .predict()"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_train.py -v
```

Expected: `ImportError` — `src.train` does not exist yet.

- [ ] **Step 3: Write `src/train.py`**

```python
"""
Training module: train 3 models and log each as a separate MLflow run.
"""
import time

import lightgbm as lgb
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MODELS = {
    "lr_baseline": lambda seed: Ridge(alpha=1.0),
    "rf_100_trees": lambda seed: RandomForestRegressor(n_estimators=100, random_state=seed),
    "lgbm_default": lambda seed: lgb.LGBMRegressor(random_state=seed, verbose=-1),
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _train_one(
    run_name: str,
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: dict,
    dataset_hash: str,
) -> dict:
    features = config["model"]["features"]
    seed = config["model"]["seed"]

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_param("model_name", run_name)
        mlflow.log_param("seed", seed)
        mlflow.log_param("dataset_hash", dataset_hash)
        mlflow.log_params(model.get_params())

        model.fit(X_train[features], y_train)

        start = time.perf_counter()
        y_pred = model.predict(X_test[features])
        latency_ms = (time.perf_counter() - start) / len(y_test) * 1000

        metrics = compute_metrics(y_test.values, y_pred)
        metrics["latency_ms_per_sample"] = round(latency_ms, 4)
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(model, artifact_path="model")

        print(
            f"[{run_name}] RMSE={metrics['rmse']:.4f} "
            f"MAE={metrics['mae']:.4f} R²={metrics['r2']:.4f}"
        )

        return {
            "run_id": run.info.run_id,
            "run_name": run_name,
            "metrics": metrics,
        }


def run_all(
    train: pd.DataFrame,
    test: pd.DataFrame,
    config: dict,
    dataset_hash: str,
) -> list[dict]:
    features = config["model"]["features"]
    target = config["model"]["target"]
    seed = config["model"]["seed"]

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]

    results = []
    for run_name, model_fn in MODELS.items():
        result = _train_one(
            run_name=run_name,
            model=model_fn(seed),
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            config=config,
            dataset_hash=dataset_hash,
        )
        results.append(result)

    return results
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_train.py -v
```

Expected: 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/train.py tests/test_train.py
git commit -m "feat: training module — Ridge/RF/LightGBM with MLflow logging"
```

---

## Task 5: Evaluation & Registry Module (TDD)

**Files:**
- Create: `src/evaluate.py`
- Create: `tests/test_evaluate.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_evaluate.py`:

```python
import pytest

from src.evaluate import select_best


def test_select_best_picks_lowest_rmse():
    results = [
        {"run_id": "a", "run_name": "model_a", "metrics": {"rmse": 0.80, "mae": 0.5}},
        {"run_id": "b", "run_name": "model_b", "metrics": {"rmse": 0.50, "mae": 0.4}},
        {"run_id": "c", "run_name": "model_c", "metrics": {"rmse": 0.90, "mae": 0.6}},
    ]
    best = select_best(results)
    assert best["run_id"] == "b"
    assert best["metrics"]["rmse"] == 0.50


def test_select_best_single_result():
    results = [{"run_id": "x", "run_name": "only", "metrics": {"rmse": 0.7, "mae": 0.5}}]
    assert select_best(results)["run_id"] == "x"


def test_select_best_raises_on_empty():
    with pytest.raises((ValueError, IndexError)):
        select_best([])
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_evaluate.py -v
```

Expected: `ImportError` — `src.evaluate` does not exist yet.

- [ ] **Step 3: Write `src/evaluate.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_evaluate.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/evaluate.py tests/test_evaluate.py
git commit -m "feat: evaluate module — select best model by RMSE, register to MLflow"
```

---

## Task 6: Predict Module

**Files:**
- Create: `src/predict.py`

No standalone unit test for `predict.py` — it wraps MLflow registry I/O tested implicitly via the API tests in Task 8.

- [ ] **Step 1: Write `src/predict.py`**

```python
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
```

- [ ] **Step 2: Commit**

```bash
git add src/predict.py
git commit -m "feat: predict module — load Production model from MLflow registry"
```

---

## Task 7: API Schemas (TDD)

**Files:**
- Create: `api/schemas.py`
- Create: `tests/test_schemas.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_schemas.py`:

```python
import pytest
from pydantic import ValidationError

from api.schemas import WineFeatures, PredictionResponse

VALID_INPUT = {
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


def test_wine_features_valid_input():
    f = WineFeatures(**VALID_INPUT)
    assert f.wine_type == 0
    assert f.alcohol == 9.4


def test_wine_features_rejects_invalid_wine_type():
    bad = {**VALID_INPUT, "wine_type": 5}
    with pytest.raises(ValidationError):
        WineFeatures(**bad)


def test_wine_features_rejects_missing_field():
    bad = {k: v for k, v in VALID_INPUT.items() if k != "pH"}
    with pytest.raises(ValidationError):
        WineFeatures(**bad)


def test_prediction_response_fields():
    r = PredictionResponse(prediction=5.8, model_version="3")
    assert r.prediction == 5.8
    assert r.model_version == "3"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_schemas.py -v
```

Expected: `ImportError` — `api.schemas` does not exist yet.

- [ ] **Step 3: Write `api/schemas.py`**

```python
from pydantic import BaseModel, Field


class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float
    wine_type: int = Field(..., ge=0, le=1, description="0 = red, 1 = white")


class PredictionResponse(BaseModel):
    prediction: float
    model_version: str
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_schemas.py -v
```

Expected: 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add api/schemas.py tests/test_schemas.py
git commit -m "feat: API schemas — WineFeatures input and PredictionResponse output"
```

---

## Task 8: FastAPI App (TDD)

**Files:**
- Create: `api/app.py`
- Create: `tests/test_api.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_api.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_api.py -v
```

Expected: `ImportError` — `api.app` does not exist yet.

- [ ] **Step 3: Write `api/app.py`**

```python
"""
FastAPI inference service for Wine Quality Regressor.

Loads the Production model from MLflow registry at startup.
Logs every request to a JSONL monitoring file.
"""
import json
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import yaml
from fastapi import FastAPI

# Allow running from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.schemas import PredictionResponse, WineFeatures
from src.predict import load_production_model, predict

CONFIG_PATH = os.getenv("CONFIG_PATH", "config/config.yaml")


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


# Production entry point
config = _load_config()
model, model_version = load_production_model(config)
app = create_app(config, model, model_version)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_api.py -v
```

Expected: 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add api/app.py tests/test_api.py
git commit -m "feat: FastAPI app — POST /predict with monitoring logger"
```

---

## Task 9: Pipeline Orchestration

**Files:**
- Create: `scripts/run_pipeline.py`

- [ ] **Step 1: Write `scripts/run_pipeline.py`**

```python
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
```

- [ ] **Step 2: Run the full pipeline end-to-end**

```bash
cd /home/st4r4x/Projects/mlops-project
python scripts/run_pipeline.py --config config/config.yaml
```

Expected output:
```
=== [1/4] Ingestion ===
  Combined dataset: ~6497 rows, hash=...
=== [2/4] Preprocessing ===
  Train: ~5197 rows | Test: ~1300 rows
=== [3/4] Training ===
[lr_baseline] RMSE=... MAE=... R²=...
[rf_100_trees] RMSE=... MAE=... R²=...
[lgbm_default] RMSE=... MAE=... R²=...
=== [4/4] Evaluation & Registration ===
Registered '...' as 'wine-quality-regressor' v1 → Staging
Pipeline complete.
```

- [ ] **Step 3: Verify MLflow experiments were created**

```bash
mlflow ui --port 5000 &
```

Open http://localhost:5000 — confirm experiment `wine_quality_baseline` has 3 runs with logged params and metrics.

- [ ] **Step 4: Promote best model to Production (one-time manual step)**

```bash
python -c "
from mlflow.tracking import MlflowClient
import yaml

with open('config/config.yaml') as f:
    config = yaml.safe_load(f)

client = MlflowClient(tracking_uri=config['mlflow']['tracking_uri'])
name = config['mlflow']['registry_name']
versions = client.get_latest_versions(name, stages=['Staging'])
if versions:
    client.transition_model_version_stage(name=name, version=versions[0].version, stage='Production')
    print(f'Promoted v{versions[0].version} to Production')
"
```

Expected: `Promoted v1 to Production`

- [ ] **Step 5: Commit**

```bash
git add scripts/run_pipeline.py
git commit -m "feat: Pipeline class — orchestrates ingestion→preprocess→train→evaluate"
```

---

## Task 10: Retraining Script

**Files:**
- Create: `scripts/retrain.py`

- [ ] **Step 1: Write `scripts/retrain.py`**

```python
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
    client = MlflowClient(tracking_uri=config["mlflow"]["tracking_uri"])
    registry_name = config["mlflow"]["registry_name"]
    versions = client.get_latest_versions(registry_name, stages=["Production"])
    if not versions:
        return None
    run = client.get_run(versions[0].run_id)
    return float(run.data.metrics.get("rmse", float("inf")))


def _promote_to_production(config: dict, version: str) -> None:
    client = MlflowClient(tracking_uri=config["mlflow"]["tracking_uri"])
    registry_name = config["mlflow"]["registry_name"]

    # Archive current Production model(s)
    for v in client.get_latest_versions(registry_name, stages=["Production"]):
        client.transition_model_version_stage(
            name=registry_name, version=v.version, stage="Archived"
        )

    client.transition_model_version_stage(
        name=registry_name, version=version, stage="Production"
    )
    print(f"Promoted v{version} to Production.")


def run(new_data_path: str, config: dict) -> None:
    # Replace combined.csv with new data
    raw_dir = config["data"]["raw_dir"]
    dest = os.path.join(raw_dir, config["data"]["combined_filename"])
    shutil.copy(new_data_path, dest)
    print(f"Loaded new data from {new_data_path} ({os.path.getsize(dest):,} bytes)")

    prod_rmse = _get_production_rmse(config)
    print(f"Current Production RMSE: {prod_rmse}")

    pipeline = Pipeline(config)
    df = pipeline.ingest()
    pipeline.preprocess(df)
    pipeline.train()
    version = pipeline.evaluate()

    new_rmse = min(r["metrics"]["rmse"] for r in pipeline._results)
    print(f"New model RMSE: {new_rmse:.4f}")

    if prod_rmse is None or new_rmse < prod_rmse:
        _promote_to_production(config, version)
    else:
        print(
            f"New RMSE ({new_rmse:.4f}) did not beat Production ({prod_rmse:.4f}). "
            "Keeping current Production model."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrain and auto-promote if RMSE improves")
    parser.add_argument("--data", required=True, help="Path to new combined CSV")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    run(args.data, load_config(args.config))
```

- [ ] **Step 2: Run a smoke test with existing combined data**

```bash
python scripts/retrain.py \
  --data data/raw/combined.csv \
  --config config/config.yaml
```

Expected: pipeline runs, compares RMSE against current Production, prints outcome.

- [ ] **Step 3: Commit**

```bash
git add scripts/retrain.py
git commit -m "feat: retrain script — auto-promote if new model beats Production RMSE"
```

---

## Task 11: Full Test Suite

- [ ] **Step 1: Run the full test suite**

```bash
pytest tests/ -v --tb=short
```

Expected: all tests PASS (ingestion: 4, preprocessing: 4, train: 4, evaluate: 3, schemas: 4, api: 5 = **24 tests**).

- [ ] **Step 2: Commit if any tests were fixed during this run**

Only commit if changes were made to fix failing tests discovered here.

```bash
git add -p
git commit -m "fix: test suite cleanup"
```

---

## Task 12: Documentation & Dockerfile

**Files:**
- Create: `README.md`
- Create: `docs/architecture.md`
- Create: `docs/decisions/ADR-001-model-choice.md`
- Create: `Dockerfile`

- [ ] **Step 1: Write `README.md`**

```markdown
# MLOps Wine Quality Regressor

Production-style MLOps system: experiment tracking, model registry, API serving, retraining.

## Setup

```bash
pip install -r requirements.txt
```

## Run the Pipeline

```bash
python scripts/run_pipeline.py --config config/config.yaml
```

This will:
1. Download UCI Wine Quality data (red + white)
2. Merge, preprocess, and split the dataset
3. Train Ridge Regression, Random Forest, and LightGBM
4. Log all runs to MLflow
5. Register the best model (by RMSE) to the Model Registry → Staging

## Promote to Production

```bash
mlflow ui  # open http://localhost:5000, promote Staging → Production manually
```

Or promote via the CLI:

```bash
python -c "
from mlflow.tracking import MlflowClient; import yaml
config = yaml.safe_load(open('config/config.yaml'))
c = MlflowClient(tracking_uri=config['mlflow']['tracking_uri'])
name = config['mlflow']['registry_name']
v = c.get_latest_versions(name, stages=['Staging'])[0]
c.transition_model_version_stage(name=name, version=v.version, stage='Production')
print(f'Promoted v{v.version}')
"
```

## Serve the API

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "fixed_acidity": 7.4, "volatile_acidity": 0.70, "citric_acid": 0.0,
    "residual_sugar": 1.9, "chlorides": 0.076, "free_sulfur_dioxide": 11.0,
    "total_sulfur_dioxide": 34.0, "density": 0.9978, "pH": 3.51,
    "sulphates": 0.56, "alcohol": 9.4, "wine_type": 0
  }'
```

Response:
```json
{"prediction": 5.72, "model_version": "1"}
```

## Retrain

```bash
python scripts/retrain.py --data data/raw/new_batch.csv
```

Auto-promotes to Production if RMSE improves.

## Run Tests

```bash
pytest tests/ -v
```

## Project Structure

```
├── data/raw/          # Downloaded CSVs + combined.csv
├── data/processed/    # train/test parquet + scaler
├── data/monitoring/   # JSONL prediction log
├── src/               # Core ML modules
├── api/               # FastAPI service
├── scripts/           # Pipeline + retrain entry points
├── config/            # config.yaml
├── mlruns/            # MLflow tracking (git-ignored)
└── docs/              # Architecture + ADRs
```
```

- [ ] **Step 2: Write `docs/architecture.md`**

```markdown
# System Architecture

## Flow

```
UCI CSVs → ingestion.py → preprocessing.py → train.py → evaluate.py
                                                              ↓
                                                    MLflow Model Registry
                                                              ↓
                                                         api/app.py
                                                              ↓
                                                    POST /predict → client
                                                              ↓
                                               data/monitoring/predictions.log
```

## Components

| Component | File | Responsibility |
|---|---|---|
| Ingestion | `src/ingestion.py` | Download, merge, validate, hash dataset |
| Preprocessing | `src/preprocessing.py` | Impute, scale, stratified split |
| Training | `src/train.py` | 3 MLflow runs (Ridge, RF, LightGBM) |
| Evaluation | `src/evaluate.py` | Select best RMSE, register to registry |
| Predict | `src/predict.py` | Load Production model, run inference |
| API | `api/app.py` | FastAPI POST /predict + monitoring |
| Pipeline | `scripts/run_pipeline.py` | Orchestrates all steps in order |
| Retrain | `scripts/retrain.py` | New data → pipeline → auto-promote |

## MLflow Strategy

- Tracking: file-based (`mlruns/`)
- UI: `mlflow ui` on port 5000
- Experiment: `wine_quality_baseline`
- Registry: `wine-quality-regressor`
- Stage flow: Staging → Production (manual or via retrain.py)

## Monitoring

Each API call appends a JSON line to `data/monitoring/predictions.log`:

```json
{
  "timestamp": "2026-04-16T12:00:00+00:00",
  "model_version": "1",
  "prediction": 5.72,
  "input_stats": {"mean": 3.12, "min": 0.0, "max": 34.0}
}
```
```

- [ ] **Step 3: Write `docs/decisions/ADR-001-model-choice.md`**

```markdown
# ADR-001: Model Choice — Lightweight Tabular Models

## Context

This project demonstrates MLOps maturity on the UCI Wine Quality dataset (12 features, ~6,500 rows, regression task). Model complexity is explicitly a non-goal per the project spec.

## Options

**A — Deep learning (e.g. MLP, TabNet)**
- Higher potential accuracy
- Heavier dependencies (PyTorch/TensorFlow)
- Slower training, harder to introspect
- Overkill for 12-feature tabular regression

**B — Lightweight scikit-learn + LightGBM**
- Ridge Regression: interpretable baseline
- Random Forest: non-linear, no feature scaling required (but we scale anyway for consistency)
- LightGBM: fast gradient boosting, strong tabular performance
- All support `mlflow.sklearn.log_model` natively
- Fast iteration — full pipeline runs in <60 seconds

## Decision

Option B. Lightweight models maximize traceability and reproducibility without adding training infrastructure complexity.

## Consequences

- Expected R² ceiling: ~0.65 on wine quality (label noise is inherent in subjective quality scores)
- Model artifacts are small (<5MB), easy to version and serve
- If a more accurate model is needed later, LightGBM hyperparameter tuning is the natural next step
```

- [ ] **Step 4: Write `Dockerfile`**

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config/ config/
COPY src/ src/
COPY api/ api/

ENV CONFIG_PATH=config/config.yaml

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 5: Commit all documentation**

```bash
git add README.md docs/architecture.md docs/decisions/ADR-001-model-choice.md Dockerfile
git commit -m "docs: README, architecture, ADR-001, Dockerfile"
```

---

## Task 13: End-to-End Verification

- [ ] **Step 1: Run full test suite one final time**

```bash
pytest tests/ -v
```

Expected: all 24 tests PASS, 0 failures.

- [ ] **Step 2: Verify one-command pipeline**

```bash
python scripts/run_pipeline.py --config config/config.yaml
```

Expected: completes without error, 3 MLflow runs created, model registered.

- [ ] **Step 3: Start API and smoke test**

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 &
sleep 2
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "fixed_acidity": 7.4, "volatile_acidity": 0.70, "citric_acid": 0.0,
    "residual_sugar": 1.9, "chlorides": 0.076, "free_sulfur_dioxide": 11.0,
    "total_sulfur_dioxide": 34.0, "density": 0.9978, "pH": 3.51,
    "sulphates": 0.56, "alcohol": 9.4, "wine_type": 0
  }' | python -m json.tool
```

Expected:
```json
{
    "prediction": 5.72,
    "model_version": "1"
}
```

- [ ] **Step 4: Verify monitoring log was created**

```bash
cat data/monitoring/predictions.log
```

Expected: 1 JSON line with timestamp, prediction, model_version, input_stats.

- [ ] **Step 5: Final commit**

```bash
git add .
git commit -m "chore: end-to-end verification complete — all systems operational"
```

---

## Definition of Done Checklist

- [ ] `pytest tests/ -v` → 24 tests PASS
- [ ] `python scripts/run_pipeline.py` → runs end-to-end in <5 minutes
- [ ] MLflow UI shows 3 runs under `wine_quality_baseline`
- [ ] Model registered in registry as `wine-quality-regressor`
- [ ] `POST /predict` returns `{"prediction": float, "model_version": string}`
- [ ] `data/monitoring/predictions.log` written on each API call
- [ ] `python scripts/retrain.py --data data/raw/combined.csv` runs without error
- [ ] README covers setup, pipeline run, API usage, retrain
