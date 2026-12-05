# RetailSense: demand forecasting and replenishment

Work in progress. Plan and task list: [tasks/plan.md](tasks/plan.md), [tasks/todo.md](tasks/todo.md).

## Data
Kaggle competition **Store Sales - Time Series Forecasting** (Corporacion Favorita, Ecuador).
The data is not committed. Download it and put these five files in `data/raw/`:
`train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`.

## Rebuild everything with one command
After the setup below (virtual environment active, five files in `data/raw/`):
```powershell
dvc repro      # runs only the steps whose code, data or settings changed (full run: a few hours)
dvc status     # shows what is out of date
```
Settings live in `params.yaml`, the steps in `dvc.yaml`, headline numbers in `metrics/`.
The model registry (`mlflow.db`) and DVC's data cache stay on this computer; no remote storage is set up.
`models.compare` (tuning study) is a one-off and is not part of `dvc repro`.

## Forecasting service
`dvc repro` also builds `models/serving/` (champion model, range models, feature rows of the 16 forecast days).
With Docker Desktop running:
```powershell
docker compose up --build      # then open http://127.0.0.1:8000/docs
docker compose down            # stop it
```
Without Docker: `uvicorn retailsense.serving.api:create_app --factory`.
- `GET /health`, `GET /forecast?store=1&family=BEVERAGES&horizon=16`
- `POST /replenish` with `{"store": 1, "family": "BEVERAGES", "stock_on_hand": 2000}`
- Response times: [reports/latency.md](reports/latency.md) (`python -m retailsense.serving.latency`)

Limits: forecasts cover only the 16 days after the data ends; there is no login, so it listens on this
computer only. `forecast` and its reasons come from the champion model; `p10`/`p50`/`p90` come from separate
range models, so `forecast` can occasionally fall just outside the range (0.3% of 2,400 sampled days).

## Checks
- **Data gate:** `python -m retailsense.data.prepare` (the first `dvc repro` step) stops on wrong columns,
  missing or negative values, duplicate rows, unknown stores or wrong forecast dates.
- **CI** (`.github/workflows/ci.yml`): lint, tests on made-up data, and a container smoke test with a
  made-up model. It checks that the code works, not that the forecasts are accurate.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
python -m retailsense.data.prepare   # data/raw/*.csv -> data/processed/*.parquet
python -m retailsense.features.build  # -> data/processed/features.parquet
python -m retailsense.models.baselines  # -> reports/baselines.md
python -m retailsense.models.train      # -> reports/lightgbm.md (about 5-20 minutes)
python -m retailsense.models.compare    # -> reports/model_comparison.md (tuning + ETS, 30-60 minutes)
python -m retailsense.models.quantile   # -> reports/intervals.md (about 90 minutes)
python -m retailsense.models.explain    # -> reports/explanations.md, models/lightgbm.txt
python -m retailsense.decision.simulate  # -> reports/replenishment.md (assumed costs)
python -m retailsense.analysis.segments   # -> reports/abc_xyz.md
python -m retailsense.analysis.promo_lift  # -> reports/promo_lift.md
python -m retailsense.models.registry     # -> models/lightgbm.txt, registered as `champion`
mlflow ui --backend-store-uri sqlite:///mlflow.db  # browse the logged runs
pytest
```
