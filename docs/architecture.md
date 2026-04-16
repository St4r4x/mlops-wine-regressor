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
| Ingestion | `src/ingestion.py` | Download, merge, validate schema, hash dataset |
| Preprocessing | `src/preprocessing.py` | Impute missing, scale features, stratified split |
| Training | `src/train.py` | 3 MLflow runs (Ridge, RF, LightGBM), log params/metrics/artifacts |
| Evaluation | `src/evaluate.py` | Select best RMSE, register to MLflow Model Registry |
| Predict | `src/predict.py` | Load Production model + version, run inference |
| API | `api/app.py` | FastAPI POST /predict, JSONL monitoring logger |
| Pipeline | `scripts/run_pipeline.py` | Config-driven Pipeline class, orchestrates all steps |
| Retrain | `scripts/retrain.py` | New data → pipeline → compare RMSE → auto-promote |

## MLflow Strategy

- **Tracking:** file-based, writes to `mlruns/` in project root
- **UI:** `mlflow ui` on port 5000
- **Experiment:** `wine_quality_baseline`
- **Registry:** `wine-quality-regressor`
- **Stage flow:** Staging (auto after training) → Production (manual or via retrain.py)
- **Each run logs:** model name, hyperparameters, seed, dataset md5 hash, RMSE, MAE, R², inference latency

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

## Configuration

All settings in `config/config.yaml`. No hardcoded paths anywhere in source files.

Key sections: `data` (paths, URLs), `model` (features, target, seed, val_split), `mlflow` (tracking URI, experiment, registry name), `api` (host, port).
