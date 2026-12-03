"""Model comparison: baselines, ETS on a sample, default and lightly tuned LightGBM.

Run:  python -m retailsense.models.compare   (writes reports/model_comparison.md)
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from retailsense.data.validate import KEYS, series_status
from retailsense.features.build import HORIZON
from retailsense.models.baselines import BASELINES, markdown_table
from retailsense.models.evaluate import WINDOW_STARTS, rmsle, wape
from retailsense.models.train import SELECTION_STARTS, LightGBMForecaster, log_to_mlflow, run

ETS_HISTORY_DAYS = 365


def _ets_one(sales: pd.Series, steps: int) -> np.ndarray:
    """Forecast `steps` days from one series of daily sales indexed by date."""
    daily = sales.copy()
    daily[(daily.index.month == 1) & (daily.index.day == 1)] = np.nan  # stores are shut
    sold = daily[daily > 0]
    if sold.empty:
        return np.zeros(steps)
    daily = daily[sold.index[0] :].tail(ETS_HISTORY_DAYS)
    daily = daily.fillna(daily.shift(7)).ffill().bfill()
    if len(daily) < 28 or daily.nunique() == 1:
        return np.full(steps, daily.mean())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence notes, one per series
        fit = ExponentialSmoothing(
            np.log1p(daily),
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        ).fit()
        forecast = np.expm1(np.asarray(fit.forecast(steps)))
    return np.clip(np.nan_to_num(forecast, nan=float(daily.mean())), 0.0, None)


def ets_forecast(history, future):
    """Harness model: Holt-Winters exponential smoothing, fitted separately to each series."""
    last = history["date"].max()
    steps = (future["date"].max() - last).days
    wanted = set(future[KEYS].itertuples(index=False, name=None))
    forecasts = {}
    for key, rows in history.groupby(KEYS, observed=True):
        if key in wanted:
            series = rows.set_index("date")["sales"].sort_index()
            series = series.reindex(pd.date_range(series.index[0], last))  # missing days -> blank
            forecasts[key] = _ets_one(series, steps)
    offsets = (future["date"] - last).dt.days.to_numpy() - 1
    keys = future[KEYS].itertuples(index=False, name=None)
    return np.array([forecasts[k][o] if k in forecasts else 0.0 for k, o in zip(keys, offsets, strict=True)])


def sample_series(history: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    """A random set of series that were alive at the end of `history`."""
    status = series_status(history, as_of=history["date"].max())
    alive = status.loc[status["status"] == "active", KEYS].sort_values(KEYS)
    return alive.sample(n=min(size, len(alive)), random_state=seed).reset_index(drop=True)


def score_windows(predictions: pd.DataFrame, starts) -> dict:
    """RMSLE per window plus mean RMSLE and WAPE from row-level predictions."""
    row, errors, shares = {}, [], []
    for start in starts:
        window = predictions[predictions["date"].between(start, start + pd.Timedelta(days=HORIZON - 1))]
        errors.append(rmsle(window["sales"], window["predicted"]))
        shares.append(wape(window["sales"], window["predicted"]))
        row[start.strftime("%m-%d")] = errors[-1]
    return row | {"mean_rmsle": float(np.mean(errors)), "mean_wape": float(np.mean(shares))}


def tune(candidates: dict, score) -> tuple[str, pd.DataFrame]:
    """Pick the candidate with the lowest score(name, overrides, starts) on the selection windows."""
    scores = {name: score(name, overrides, SELECTION_STARTS) for name, overrides in candidates.items()}
    table = pd.DataFrame({"mean_rmsle": pd.Series(scores)}).rename_axis("candidate")
    return table["mean_rmsle"].idxmin(), table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--out", type=Path, default=Path("reports/model_comparison.md"))
    args = parser.parse_args()

    config = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    base, training, tuning = config["lightgbm"], config["training"], config["tuning"]
    sales = pd.read_parquet(args.data_dir / "train.parquet")
    features = pd.read_parquet(args.data_dir / "features.parquet")

    def lightgbm(overrides):
        # All history: chosen in Task 5 on the same selection windows.
        return LightGBMForecaster(
            features, base | overrides, training["max_rounds"], training["early_stopping"]
        )

    def timed(name, model, data, starts):
        started = time.perf_counter()
        scores, predictions = run(model, data, starts)
        seconds = time.perf_counter() - started
        mean = scores[scores["family"] == "ALL"]["rmsle"].mean()
        print(f"{name}: mean RMSLE {mean:.4f}  {seconds:,.0f}s", flush=True)
        return scores, predictions, seconds

    def tuning_score(name, overrides, starts):
        model = lightgbm(overrides)
        scores, _, seconds = timed(f"tune {name}", model, sales, starts)
        log_to_mlflow(f"tune - {name}", base | overrides, scores, model.fits, seconds)
        return scores[scores["family"] == "ALL"]["rmsle"].mean()

    candidates = {"default": {}, **tuning["candidates"]}
    best, tuning_table = tune(candidates, tuning_score)

    # Every series, on the scoring windows.
    models = dict(BASELINES)
    models["lightgbm_default"] = lightgbm({})
    if best != "default":
        models["lightgbm_tuned"] = lightgbm(candidates[best])
    predictions, seconds = {}, {}
    for name, model in models.items():
        scores, predictions[name], seconds[name] = timed(name, model, sales, WINDOW_STARTS)
        if isinstance(model, LightGBMForecaster):
            log_to_mlflow(f"compare - {name}", model.params, scores, model.fits, seconds[name])

    # The same sample of series for everything, because ETS fits one model per series.
    before = sales[sales["date"] < WINDOW_STARTS[0]]
    sample = sample_series(before, tuning["ets_sample_size"], base["seed"])
    _, ets_predictions, ets_seconds = timed(
        "ets (sample)", ets_forecast, sales.merge(sample, on=KEYS), WINDOW_STARTS
    )

    def table(rows, times):
        result = pd.DataFrame({name: score_windows(p, WINDOW_STARTS) for name, p in rows.items()}).T
        result["seconds"] = pd.Series(times)
        return result.sort_values("mean_rmsle").rename_axis("model")

    everything = table(predictions, seconds)
    on_sample = {name: p.merge(sample, on=KEYS) for name, p in predictions.items()}
    sampled = table(on_sample | {"ets": ets_predictions}, seconds | {"ets": ets_seconds})

    ranking = [
        f"{place}. `{name}`: mean RMSLE {row['mean_rmsle']:.3f}"
        for place, (name, row) in enumerate(everything.iterrows(), start=1)
    ]
    sections = [
        "# Model comparison",
        "Built by `python -m retailsense.models.compare`. Same three 16-day windows and metrics for "
        "every model; dead series are forecast 0. Lower is better. `seconds` is the wall time to fit "
        "and forecast all three windows on this machine.",
        "## Tuning (windows 05-28 and 06-13 only, never the scoring windows)",
        markdown_table(tuning_table),
        f"**Picked: {best}** ({candidates[best] or 'settings in params.yaml'}).",
        "## All 1,782 series",
        markdown_table(everything),
        "\n".join(ranking),
        f"## Sample of {len(sample)} live series (the only place ETS is compared)",
        "Drawn at random from series alive before the first window. For LightGBM, `seconds` is for "
        "training on all series.",
        markdown_table(sampled),
    ]
    args.out.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print("\n".join([markdown_table(tuning_table), markdown_table(everything), markdown_table(sampled)]))


if __name__ == "__main__":
    main()
