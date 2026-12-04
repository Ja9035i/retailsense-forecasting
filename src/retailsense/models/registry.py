"""Train the final model on all sales, save it, and register it in MLflow as `champion`.

Run:  python -m retailsense.models.registry

The newest trained model always becomes champion. Compare metrics/forecast.json before relying on it.
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from retailsense.data.validate import KEYS
from retailsense.metrics import write_metrics
from retailsense.models.train import LightGBMForecaster

TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "retailsense-demand"
ALIAS = "champion"


def train_final(sales, features, future, config) -> LightGBMForecaster:
    """Fit on every day of sales; the forecaster keeps the booster and how it was fitted."""
    training = config["training"]
    model = LightGBMForecaster(
        features, config["lightgbm"], training["max_rounds"], training["early_stopping"]
    )
    model(sales, future[["date", *KEYS]])
    return model


def register(booster, params: dict, tracking_uri: str = TRACKING_URI) -> int:
    """Store the model as a new version and move the `champion` alias to it."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("retailsense")
    with mlflow.start_run(run_name="final model"):
        mlflow.log_params(params)
        info = mlflow.lightgbm.log_model(booster, name="model", registered_model_name=MODEL_NAME)
    version = int(info.registered_model_version)
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, ALIAS, str(version))
    return version


def load_champion(tracking_uri: str = TRACKING_URI):
    """The LightGBM booster currently marked `champion`."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    return mlflow.lightgbm.load_model(f"models:/{MODEL_NAME}@{ALIAS}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--model", type=Path, default=Path("models/lightgbm.txt"))
    args = parser.parse_args()

    config = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    sales, features, future = (
        pd.read_parquet(args.data_dir / f"{name}.parquet") for name in ["train", "features", "test"]
    )
    model = train_final(sales, features, future, config)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    model.booster.save_model(args.model)
    version = register(model.booster, config["lightgbm"])
    fit = model.fits[-1]
    write_metrics(Path("metrics/final_model.json"), {"trees": fit["rounds"], "training_rows": fit["rows"]})
    print(f"trained {fit['rounds']} trees -> {args.model}; registry version {version} is {ALIAS}")


if __name__ == "__main__":
    main()
