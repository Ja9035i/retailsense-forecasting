"""Global LightGBM model on log1p(sales), scored with the shared harness and logged to MLflow.

Run:  python -m retailsense.models.train   (writes reports/lightgbm.md)
"""

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from retailsense.data.validate import KEYS
from retailsense.features.build import FEATURES, HORIZON
from retailsense.metrics import write_metrics
from retailsense.models.baselines import markdown_table, weekday_mean_4, zero_dead
from retailsense.models.evaluate import WINDOW_STARTS, evaluate, rmsle, wape

CATEGORICAL = ["store_nbr", "family", "city", "state", "type", "cluster"]
# Used to make choices (such as the training start); both end before the first scoring window.
SELECTION_STARTS = [pd.Timestamp("2017-05-28"), pd.Timestamp("2017-06-13")]
MATCH = ["date", *KEYS]


def training_rows(features: pd.DataFrame, before, train_start=None) -> pd.DataFrame:
    """Trainable rows strictly before `before`, optionally from `train_start`."""
    chosen = features["trainable"] & (features["date"] < before)
    if train_start is not None:
        chosen &= features["date"] >= pd.Timestamp(train_start)
    return features[chosen]


class LightGBMForecaster:
    """A harness model: model(history, future) -> forecasts.

    Every feature already looks at least 16 days back, and training uses only rows before
    the window. The number of trees is picked on the 16 days just before the window,
    then the model is refitted on everything before the window with that number.
    """

    def __init__(self, features, params, max_rounds, early_stopping, train_start=None):
        self.features = features.astype({column: "category" for column in CATEGORICAL})
        self.params = params
        self.max_rounds = max_rounds
        self.early_stopping = early_stopping
        self.train_start = train_start
        self.fits = []  # one record per forecast, for reporting
        self.booster = None

    def _dataset(self, rows, reference=None):
        return lgb.Dataset(rows[FEATURES], label=np.log1p(rows["sales"]), reference=reference)

    def __call__(self, history, future):
        start = future["date"].min()
        validation_start = start - pd.Timedelta(days=HORIZON)
        known = training_rows(self.features, start, self.train_start)
        earlier = known[known["date"] < validation_start]
        validation = known[known["date"] >= validation_start]

        train_set = self._dataset(earlier)
        trial = lgb.train(
            self.params,
            train_set,
            num_boost_round=self.max_rounds,
            valid_sets=[self._dataset(validation, reference=train_set)],
            callbacks=[lgb.early_stopping(self.early_stopping, verbose=False)],
        )
        rounds = trial.best_iteration or self.max_rounds
        self.booster = lgb.train(self.params, self._dataset(known), num_boost_round=rounds)
        self.fits.append(
            {
                "start": start,
                "validation": (validation["date"].min(), validation["date"].max()),
                "rounds": rounds,
                "rows": len(known),
            }
        )
        return self._predict(future)

    def _predict(self, future):
        window = self.features[self.features["date"].between(future["date"].min(), future["date"].max())]
        keys = window[MATCH].astype({"store_nbr": int, "family": str})
        wanted = future[MATCH].astype({"store_nbr": int, "family": str})
        position = wanted.merge(keys.assign(position=np.arange(len(keys))), on=MATCH, how="left")["position"]
        if position.isna().any():
            raise ValueError(f"no features for {int(position.isna().sum())} rows to forecast")
        rows = window.iloc[position.astype(int)]
        return np.clip(np.expm1(self.booster.predict(rows[FEATURES])), 0.0, None)


def run(model, sales, starts):
    """Evaluate a model (dead series forced to 0) and keep its row-level predictions."""
    kept = []
    wrapped = zero_dead(model)

    def recording(history, future):
        predicted = wrapped(history, future)
        kept.append(future.assign(predicted=predicted))
        return predicted

    scores = evaluate(recording, sales, starts)
    predictions = pd.concat(kept, ignore_index=True)
    actual = sales[[*MATCH, "sales"]]
    return scores, predictions.merge(actual, on=MATCH, how="left", validate="one_to_one")


def segment_scores(predictions: pd.DataFrame, column: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            name: {
                "rmsle": rmsle(part["sales"], part["predicted"]),
                "wape": wape(part["sales"], part["predicted"]),
            }
            for name, part in predictions.groupby(column, observed=True)
        }
    ).T.rename_axis(column)


def window_table(scores_by_model: dict) -> pd.DataFrame:
    """RMSLE per window plus mean RMSLE and WAPE, one row per model."""
    rows = {}
    for name, scores in scores_by_model.items():
        overall = scores[scores["family"] == "ALL"]
        by_window = zip(overall["window"], overall["rmsle"], strict=True)
        row = {start.strftime("%m-%d"): value for start, value in by_window}
        row |= {"mean_rmsle": overall["rmsle"].mean(), "mean_wape": overall["wape"].mean()}
        rows[name] = row
    return pd.DataFrame(rows).T.rename_axis("model")


def log_to_mlflow(name, params, scores, fits, seconds):
    import mlflow

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("retailsense")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        overall = scores[scores["family"] == "ALL"]
        for row in overall.itertuples():
            mlflow.log_metric(f"rmsle_{row.window:%m_%d}", row.rmsle)
            mlflow.log_metric(f"wape_{row.window:%m_%d}", row.wape)
        mlflow.log_metric("mean_rmsle", overall["rmsle"].mean())
        mlflow.log_metric("seconds", seconds)
        for number, fit in enumerate(fits, start=1):
            mlflow.log_metric("rounds", fit["rounds"], step=number)
        mlflow.log_text(scores.to_csv(index=False), "scores.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--out", type=Path, default=Path("reports/lightgbm.md"))
    args = parser.parse_args()

    config = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    params, training = config["lightgbm"], config["training"]
    sales = pd.read_parquet(args.data_dir / "train.parquet")
    features = pd.read_parquet(args.data_dir / "features.parquet")

    def experiment(name, train_start, starts):
        started = time.perf_counter()
        model = LightGBMForecaster(
            features, params, training["max_rounds"], training["early_stopping"], train_start
        )
        scores, predictions = run(model, sales, starts)
        seconds = time.perf_counter() - started
        logged = {**params, **training, "train_start": train_start or "all history"}
        logged.pop("train_start_options")
        log_to_mlflow(name.replace(":", " -"), logged, scores, model.fits, seconds)
        mean = scores[scores["family"] == "ALL"]["rmsle"].mean()
        print(f"{name}: mean RMSLE {mean:.4f}  {seconds:,.0f}s", flush=True)
        return model, scores, predictions

    # 1. Choose the training start on windows before the scoring windows.
    selection = {}
    for option in training["train_start_options"]:
        label = f"from {option}" if option else "all history"
        selection[label] = (option, experiment(f"select: {label}", option, SELECTION_STARTS)[1])
    selection_table = window_table({label: scores for label, (_, scores) in selection.items()})
    chosen = selection_table["mean_rmsle"].idxmin()
    train_start = selection[chosen][0]

    # 2. Score the chosen setup once on the three scoring windows.
    model, scores, predictions = experiment(f"final: {chosen}", train_start, WINDOW_STARTS)
    baseline = evaluate(zero_dead(weekday_mean_4), sales, WINDOW_STARTS)

    compare = window_table({"lightgbm": scores, "weekday_mean_4": baseline})
    families = pd.DataFrame(
        {
            name: table[~table["family"].isin(["ALL", "ALL_LIVE"])].groupby("family")["rmsle"].mean()
            for name, table in [("lightgbm", scores), ("weekday_mean_4", baseline)]
        }
    ).sort_values("lightgbm", ascending=False)
    families.index.name = "family"

    stores = pd.read_parquet(args.data_dir / "stores.parquet")[["store_nbr", "type"]]
    predictions = predictions.merge(stores, on="store_nbr", how="left")
    predictions["promotion"] = np.where(predictions["onpromotion"] > 0, "on promotion", "no promotion")

    gain = pd.Series(model.booster.feature_importance("gain"), index=FEATURES)
    gain = (gain / gain.sum()).sort_values(ascending=False).head(10).to_frame("share_of_gain")
    gain.index.name = "feature"

    windows = [start.strftime("%m-%d") for start in WINDOW_STARTS]
    wins = int((compare.loc["lightgbm", windows] < compare.loc["weekday_mean_4", windows]).sum())
    sections = [
        "# LightGBM",
        "Built by `python -m retailsense.models.train`. One model for all 1,782 series on log1p(sales); "
        "settings in `params.yaml`; runs logged in MLflow (`mlflow.db`). Dead series are forecast 0. "
        "Lower is better.",
        "## Choosing the training start (windows 05-28 and 06-13, before the scoring windows)",
        markdown_table(selection_table),
        f"**Chosen: {chosen}.**",
        "## Scoring windows against the best baseline",
        markdown_table(compare),
        f"LightGBM beats the baseline in **{wins} of 3** windows. Trees used per window: "
        + ", ".join(str(fit["rounds"]) for fit in model.fits) + ".",
        "## By store type", markdown_table(segment_scores(predictions, "type")),
        "## Promotion or not", markdown_table(segment_scores(predictions, "promotion")),
        "## By product family (RMSLE, average of windows, hardest first)", markdown_table(families),
        "## What the model relies on (last window's model)", markdown_table(gain),
    ]
    write_metrics(Path("metrics/forecast.json"), compare.loc["lightgbm"].to_dict())
    args.out.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print("\n".join([markdown_table(selection_table), markdown_table(compare)]))


if __name__ == "__main__":
    main()
