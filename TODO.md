# TODO — Future Improvements

## MLOps Maturity

- [ ] **GitHub Actions CI** — auto-run test suite on every push, add passing badge to README
- [ ] **Data drift detection** — compare incoming request feature distributions vs training baseline, log alerts to monitoring file
- [ ] **Hyperparameter tuning** — Optuna sweep for LightGBM, log best params and trials to MLflow

## Developer Experience

- [ ] **Makefile** — shortcuts: `make pipeline`, `make api`, `make test`, `make retrain`
- [ ] **Pre-commit hooks** — enforce ruff + black before every commit
- [ ] **`/health` endpoint** — return model version + uptime, useful for Docker healthcheck

## Portfolio Visibility

- [ ] **Streamlit dashboard** — visualize MLflow experiment results and prediction distribution from monitoring log
- [ ] **Docker Compose** — spin up MLflow tracking server + FastAPI in one command
- [ ] **EDA notebook** — wine quality distribution, feature correlations, model comparison plots
