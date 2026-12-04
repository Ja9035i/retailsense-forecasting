# RetailSense: demand forecasting and replenishment

Work in progress. Plan and task list: [tasks/plan.md](tasks/plan.md), [tasks/todo.md](tasks/todo.md).

## Data
Kaggle competition **Store Sales - Time Series Forecasting** (Corporacion Favorita, Ecuador).
The data is not committed. Download it and put these five files in `data/raw/`:
`train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`.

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
mlflow ui --backend-store-uri sqlite:///mlflow.db  # browse the logged runs
pytest
```
