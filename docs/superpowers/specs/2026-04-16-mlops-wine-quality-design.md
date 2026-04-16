# MLOps Mini System — Wine Quality Regressor Design

**Date:** 2026-04-16  
**Status:** Approved  
**Dataset:** UCI Wine Quality (red + white combined, ~6,500 rows)  
**Task:** Regression — predict wine quality score (3–9)

---

## 1. Overview

A production-style MLOps system built around the Wine Quality dataset. The goal is to demonstrate end-to-end ML lifecycle management — experiment tracking, model registry, API serving, and automated retraining — using simple, readable code. Model accuracy is secondary to pipeline clarity and reproducibility.

---

## 2. Repository Structure

```
mlops-project/
├── data/
│   ├── raw/                    # winequality-red.csv, winequality-white.csv, combined.csv
│   └── processed/              # train.parquet, test.parquet
├── src/
│   ├── ingestion.py            # Load + merge red/white CSVs, validate schema, add wine_type
│   ├── preprocessing.py        # Impute, scale, train/test split → save to processed/
│   ├── train.py                # Train models, log all runs to MLflow
│   ├── evaluate.py             # Compute metrics, register best model
│   └── predict.py              # Load model from registry, run inference
├── api/
│   ├── app.py                  # FastAPI app — POST /predict
│   └── schemas.py              # Pydantic input/output models
├── scripts/
│   ├── run_pipeline.py         # Pipeline class orchestrating all steps
│   └── retrain.py              # New data → pipeline → compare → promote
├── config/
│   └── config.yaml             # All paths, hyperparameters, MLflow settings
├── docs/
│   ├── architecture.md
│   └── decisions/
│       └── ADR-001-model-choice.md
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 3. Data Layer

### Ingestion (`src/ingestion.py`)
- Downloads `winequality-red.csv` and `winequality-white.csv` from UCI if not present in `data/raw/`
- Merges both files, adds `wine_type` column (0 = red, 1 = white)
- Validates schema: 12 columns in raw data (11 physicochemical features + quality target), then adds wine_type
- Writes `data/raw/combined.csv`

### Features (12 total)
| Feature | Type |
|---|---|
| fixed_acidity | float |
| volatile_acidity | float |
| citric_acid | float |
| residual_sugar | float |
| chlorides | float |
| free_sulfur_dioxide | float |
| total_sulfur_dioxide | float |
| density | float |
| pH | float |
| sulphates | float |
| alcohol | float |
| wine_type | int (0=red, 1=white) |

**Target:** `quality` (float, range 3–9)

---

## 4. Training Pipeline

### Preprocessing (`src/preprocessing.py`)
- Drop duplicates
- Fill missing values with column median
- Apply `StandardScaler` to all 12 features
- Save scaler as MLflow artifact
- 80/20 train/test split, stratified on binned quality (bins: low ≤5, medium 6–7, high ≥8)
- Save splits to `data/processed/train.parquet` and `data/processed/test.parquet`

### Training (`src/train.py`)
Three models trained in separate MLflow runs under experiment `"wine_quality_baseline"`:

| Run name | Model |
|---|---|
| `lr_baseline` | Ridge Regression |
| `rf_100_trees` | Random Forest (n_estimators=100) |
| `lgbm_default` | LightGBM (default params) |

**Each run logs:**
- **Params:** model name, hyperparameters, random seed, dataset version (md5 hash of `combined.csv`)
- **Metrics:** RMSE, MAE, R² on test set + inference latency (ms/sample)
- **Artifacts:** trained model (`mlflow.sklearn.log_model`), scaler pickle, feature list JSON

### Evaluation & Registration (`src/evaluate.py`)
- After all 3 runs complete, best model by RMSE is selected
- Registered to MLflow Model Registry as `wine-quality-regressor`
- Assigned to `Staging` stage automatically
- Promotion to `Production` is manual by default, or automatic via `retrain.py` if RMSE improves

---

## 5. Pipeline Orchestration

### `Pipeline` class (`scripts/run_pipeline.py`)
```
ingest → preprocess → train → evaluate → register
```
- Holds minimal shared state: config dict, active MLflow run IDs, processed data paths
- One-command execution:
  ```bash
  python scripts/run_pipeline.py --config config/config.yaml
  ```

### Retraining (`scripts/retrain.py`)
```
new data → Pipeline(config) → MLflow run → compare RMSE vs Production → auto-promote if better
```
- Trigger: manual
  ```bash
  python scripts/retrain.py --data data/raw/new_batch.csv --config config/config.yaml
  ```
- Compares new run's RMSE against current Production model's logged RMSE
- Auto-promotes to Production if new RMSE is lower

---

## 6. Serving Layer

### FastAPI (`api/app.py`)
- Loads `Production` model from MLflow registry at startup; fails fast if none registered
- Applies saved scaler before inference

**Endpoint:** `POST /predict`

**Input (`schemas.py`):**
```json
{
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
  "wine_type": 0
}
```

**Output:**
```json
{
  "prediction": 5.8,
  "model_version": "2"
}
```

---

## 7. Monitoring

- Each request is logged to `data/monitoring/predictions.log` (JSON lines)
- Each log entry: timestamp, input feature stats (mean, min, max), prediction value, model version
- No alerting — file is inspectable manually for prediction distribution analysis

---

## 8. MLflow Strategy

- **Tracking:** file-based, writes to `mlruns/` in project root
- **UI:** `mlflow ui` (manual, port 5000)
- **Experiment name:** `wine_quality_baseline`
- **Model registry name:** `wine-quality-regressor`
- **Stages:** Staging (auto) → Production (manual or via retrain.py)

---

## 9. Configuration (`config/config.yaml`)

All paths and hyperparameters are config-driven. No hardcoded paths in source files.

Key sections:
- `data`: raw/processed paths, UCI URLs
- `model`: seed, val_split, feature list
- `mlflow`: tracking URI, experiment name, registry name
- `api`: host, port

---

## 10. Technical Stack

| Component | Library |
|---|---|
| ML models | scikit-learn, LightGBM |
| Experiment tracking | MLflow |
| API serving | FastAPI + uvicorn |
| Data validation | pydantic |
| Config | PyYAML |
| Containerization | Docker (optional) |

---

## 11. Definition of Done

- [ ] End-to-end pipeline runs with one command
- [ ] At least 3 experiment runs visible in MLflow UI
- [ ] Best model registered in MLflow Model Registry
- [ ] `POST /predict` returns predictions with model version
- [ ] Retraining script promotes better model automatically
- [ ] Monitoring log written on each API call
- [ ] Documentation complete (README, architecture.md, ADR-001)

---

## 12. Architecture Decision Records

### ADR-001 — Model Choice
**Context:** NLI / complex NLP not required; task is tabular regression on 12 features.  
**Options:** (A) Deep learning, (B) scikit-learn + LightGBM  
**Decision:** Option B — lightweight models. Justification: spec prioritizes MLOps maturity over model complexity; fast iteration, full MLflow traceability, low compute cost.  
**Consequences:** Model ceiling ~R²=0.65 on wine quality, acceptable for portfolio demonstration.
