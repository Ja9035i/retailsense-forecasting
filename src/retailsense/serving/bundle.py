"""Pack everything the web service needs into one small folder: no raw data, no MLflow.

Run:  python -m retailsense.serving.bundle   (writes models/serving/, about 25 minutes)

The folder holds the champion model, three range models (P10 / P50 / P90) trained on all sales,
the feature rows of the 16 forecast days, and meta.json (calibration, series status, settings).
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import yaml

from retailsense.data.validate import KEYS, series_status
from retailsense.features.build import FEATURES, HORIZON
from retailsense.models.evaluate import WINDOW_STARTS
from retailsense.models.quantile import COLUMNS, QUANTILES, conformal_adjustment
from retailsense.models.registry import ALIAS, MODEL_NAME, TRACKING_URI, load_champion, train_final

MODELS = ["point", *COLUMNS]


def save_bundle(path, models: dict, features, history, adjustment: float, settings: dict, version) -> None:
    """Write the folder. `history` is only used for the series status and the last day of sales."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        models[name].save_model(path / f"{name}.txt")

    end = history["date"].max()
    days = features["date"].between(end + pd.Timedelta(days=1), end + pd.Timedelta(days=HORIZON))
    rows = features.loc[days, list(dict.fromkeys(["date", *KEYS, *FEATURES]))]
    rows.to_parquet(path / "rows.parquet", index=False)

    status = series_status(history, as_of=end)
    meta = {
        "model_version": int(version),
        "adjustment": float(adjustment),
        "lead_time": settings["lead_time"],
        "safety_multiplier": settings["safety_multiplier"],
        "first_date": f"{rows['date'].min():%Y-%m-%d}",
        "last_date": f"{rows['date'].max():%Y-%m-%d}",
        "status": [[int(r.store_nbr), str(r.family), r.status] for r in status.itertuples()],
    }
    (path / "meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")


def load_bundle(path) -> tuple[dict, pd.DataFrame, dict]:
    path = Path(path)
    if not (path / "meta.json").exists():
        raise FileNotFoundError(f"no serving bundle in {path}: run python -m retailsense.serving.bundle")
    models = {name: lgb.Booster(model_file=str(path / f"{name}.txt")) for name in MODELS}
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    return models, pd.read_parquet(path / "rows.parquet"), meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--out", type=Path, default=Path("models/serving"))
    args = parser.parse_args()

    import mlflow

    config = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    sales, features, future = (
        pd.read_parquet(args.data_dir / f"{name}.parquet") for name in ["train", "features", "test"]
    )
    models = {"point": load_champion()}
    mlflow.set_tracking_uri(TRACKING_URI)
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS).version

    for name, alpha in QUANTILES.items():
        params = config["lightgbm"] | {"objective": "quantile", "alpha": alpha, "metric": "quantile"}
        fitted = train_final(sales, features, future, config | {"lightgbm": params})
        models[name] = fitted.booster
        print(f"{name}: {fitted.fits[-1]['rounds']} trees", flush=True)

    # The range is calibrated on the errors of the last 16 days, as in the backtest.
    raw = pd.read_parquet(args.data_dir / "quantile_raw.parquet")
    last = raw[(raw["window"] == WINDOW_STARTS[-1]) & raw["live"]]
    adjustment = conformal_adjustment(last["sales"], last["p10"], last["p90"])

    save_bundle(args.out, models, features, sales, adjustment, config["replenishment"], version)
    print(f"bundle -> {args.out} (champion version {version}, adjustment {adjustment:+.3f})")


if __name__ == "__main__":
    main()
