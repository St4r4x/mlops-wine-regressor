# MLOps Wine Quality Regressor

Production-style MLOps system demonstrating experiment tracking, model registry, API serving, and retraining on the UCI Wine Quality dataset.

## Setup

```bash
conda env create -f environment.yml
conda activate mlops-project
```

## Run the Pipeline

```bash
python scripts/run_pipeline.py --config config/config.yaml
```

This will:
1. Download UCI Wine Quality data (red + white, ~6,500 rows)
2. Merge, preprocess, and split the dataset
3. Train Ridge Regression, Random Forest, and LightGBM
4. Log all runs to MLflow (file-based, `mlruns/`)
5. Register the best model (by RMSE) to the Model Registry → Staging

## Promote to Production

```bash
mlflow ui  # open http://localhost:5000, promote Staging → Production manually
```

Or via CLI:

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

Auto-promotes to Production if RMSE improves over current Production model.

## Run Tests

```bash
conda run -n mlops-project pytest tests/ -v
```

## Project Structure

```
├── data/raw/          # Downloaded CSVs + combined.csv (git-ignored)
├── data/processed/    # train/test parquet + scaler (git-ignored)
├── data/monitoring/   # JSONL prediction log (git-ignored)
├── src/               # Core ML modules (ingestion, preprocessing, train, evaluate, predict)
├── api/               # FastAPI service (app.py, schemas.py)
├── scripts/           # Pipeline + retrain entry points
├── config/            # config.yaml — single source of truth
├── mlruns/            # MLflow tracking (git-ignored)
├── docs/              # Architecture + ADRs
├── environment.yml    # Conda environment spec
└── requirements.txt   # Pip dependencies
```

## Results (baseline run)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Ridge Regression | 0.758 | 0.579 | 0.287 |
| Random Forest | 0.716 | 0.540 | 0.364 |
| LightGBM | 0.725 | 0.552 | 0.348 |

Best model: **Random Forest** (registered as `wine-quality-regressor` v1)
