"""Prediction ranges: LightGBM P10 / P50 / P90 with conformal calibration and a coverage check.

Run:  python -m retailsense.models.quantile   (writes reports/intervals.md)
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from retailsense.data.validate import KEYS, series_status
from retailsense.features.build import HORIZON
from retailsense.metrics import write_metrics
from retailsense.models.baselines import markdown_table
from retailsense.models.evaluate import WINDOW_STARTS, rmsle
from retailsense.models.train import LightGBMForecaster, run

QUANTILES = {"p10": 0.1, "p50": 0.5, "p90": 0.9}
COLUMNS = list(QUANTILES)
TARGET = 0.80  # share of actual values the P10-P90 range should contain
TOLERANCE = 0.05
# The 16 days before the first scoring window, used only to calibrate that window.
CALIBRATION_START = WINDOW_STARTS[0] - pd.Timedelta(days=HORIZON)


def fix_crossing(frame: pd.DataFrame) -> pd.DataFrame:
    """The three models are trained separately, so sort each row into p10 <= p50 <= p90."""
    fixed = frame.copy()
    fixed[COLUMNS] = np.sort(frame[COLUMNS].to_numpy(dtype=float), axis=1)
    return fixed


def conformal_adjustment(actual, low, high, coverage: float = TARGET) -> float:
    """How far (on the log scale) to push both ends so that `coverage` of past values fit inside.

    For each past value, measure how far outside the range it fell (negative if inside),
    then take the `coverage` quantile of those distances (conformalized quantile regression).
    """
    y, lo, hi = (np.log1p(np.asarray(v, dtype=float)) for v in (actual, low, high))
    outside = np.sort(np.maximum(lo - y, y - hi))
    rank = min(int(np.ceil((len(outside) + 1) * coverage)), len(outside))
    return float(outside[rank - 1])


def apply_adjustment(frame: pd.DataFrame, q: float) -> pd.DataFrame:
    """Widen (q > 0) or narrow (q < 0) the range, keeping it non-negative and around p50."""
    result = frame.copy()
    low = np.expm1(np.maximum(np.log1p(frame["p10"]) - q, 0.0))
    high = np.expm1(np.maximum(np.log1p(frame["p90"]) + q, 0.0))
    result["p10"] = np.minimum(low, frame["p50"])
    result["p90"] = np.maximum(high, frame["p50"])
    return result


def predict_quantiles(models: dict, sales: pd.DataFrame, starts) -> pd.DataFrame:
    """Raw (uncalibrated) ranges for every row of every window. Dead series get 0-0-0."""
    windows = []
    for start in starts:
        merged = None
        for name, model in models.items():
            _, predictions = run(model, sales, [start])
            predictions = predictions.rename(columns={"predicted": name})
            if merged is None:
                merged = predictions
            else:
                merged[name] = predictions[name].to_numpy()  # same rows in the same order
        status = series_status(sales[sales["date"] < start], as_of=start - pd.Timedelta(days=1))
        status = merged[KEYS].merge(status[[*KEYS, "status"]], on=KEYS, how="left")["status"]
        merged["live"] = (status == "active").to_numpy()
        merged["window"] = start
        windows.append(merged)
    return fix_crossing(pd.concat(windows, ignore_index=True))


def calibrate(raw: pd.DataFrame, starts) -> tuple[pd.DataFrame, dict]:
    """Calibrate each window from the window before it. The first window is only used for that."""
    results, adjustments = [], {}
    for previous, start in zip(starts[:-1], starts[1:], strict=True):
        past = raw[(raw["window"] == previous) & raw["live"]]
        q = conformal_adjustment(past["sales"], past["p10"], past["p90"])
        current = raw[raw["window"] == start]
        adjusted = apply_adjustment(current, q)
        # Dead series stay at exactly zero.
        adjusted.loc[~current["live"], COLUMNS] = current.loc[~current["live"], COLUMNS]
        results.append(adjusted)
        adjustments[start] = q
    return pd.concat(results, ignore_index=True), adjustments


def coverage_summary(frame: pd.DataFrame, by) -> pd.DataFrame:
    """Share of actual values inside, below and above the range, and how wide the range is."""
    marks = pd.DataFrame(
        {
            "coverage": frame["sales"].between(frame["p10"], frame["p90"]),
            "below": frame["sales"] < frame["p10"],
            "above": frame["sales"] > frame["p90"],
            "width": frame["p90"] - frame["p10"],
        }
    )
    grouped = marks.groupby(frame[by], observed=True)
    table = grouped[["coverage", "below", "above"]].mean()
    table["median_width"] = grouped["width"].median()
    table["mean_width"] = grouped["width"].mean()
    return table


def _plot(raw, calibrated, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1, 2]})
    labels = [start.strftime("%m-%d") for start in WINDOW_STARTS]
    left.axhspan(TARGET - TOLERANCE, TARGET + TOLERANCE, color="0.9", label="target 75-85%")
    for name, frame in [("before calibration", raw), ("after calibration", calibrated)]:
        chosen = frame[frame["window"].isin(WINDOW_STARTS)]
        left.plot(labels, coverage_summary(chosen, "window")["coverage"], marker="o", label=name)
    left.set(title="Share of actual values inside P10-P90", ylim=(0.5, 1.0), xlabel="window start")
    left.legend()

    example = calibrated[(calibrated["store_nbr"] == 1) & (calibrated["family"] == "BEVERAGES")]
    example = example.sort_values("date")
    right.fill_between(example["date"], example["p10"], example["p90"], alpha=0.25, label="P10-P90")
    right.plot(example["date"], example["p50"], label="P50 (middle forecast)")
    right.plot(example["date"], example["sales"], color="black", linewidth=1, label="actual")
    right.set(title="Example: store 1, BEVERAGES", ylabel="units")
    right.legend()
    figure.autofmt_xdate()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _report(raw, calibrated, adjustments) -> str:
    scored_raw = raw[raw["window"].isin(WINDOW_STARTS)]
    label = {start: start.strftime("%m-%d") for start in WINDOW_STARTS}

    def by_window(frame, live_only=False):
        frame = frame[frame["live"]] if live_only else frame
        return coverage_summary(frame, "window").rename(index=label)

    after = by_window(calibrated)
    windows = pd.DataFrame(
        {
            "before": by_window(scored_raw)["coverage"],
            "after": after["coverage"],
            "after_live_series": by_window(calibrated, live_only=True)["coverage"],
            "below_p10": after["below"],
            "above_p90": after["above"],
            "median_width": after["median_width"],
            "adjustment_q": pd.Series({label[s]: q for s, q in adjustments.items()}),
        }
    ).rename_axis("window")
    passed = int(((windows["after"] - TARGET).abs() <= TOLERANCE).sum())

    live = calibrated[calibrated["live"]].copy()
    live["promotion"] = np.where(live["onpromotion"] > 0, "on promotion", "no promotion")
    live["size"] = pd.cut(
        live["p50"],
        [-np.inf, 10, 100, 1000, np.inf],
        labels=["under 10 a day", "10 to 100", "100 to 1000", "over 1000"],
    )
    families = coverage_summary(live, "family").sort_values("coverage")
    middle = np.mean([rmsle(part["sales"], part["p50"]) for _, part in calibrated.groupby("window")])

    return (
        "\n\n".join(
            [
                "# Prediction ranges (P10 / P50 / P90)",
                "Built by `python -m retailsense.models.quantile`. Three LightGBM models (low, middle, "
                "high) on log1p(sales). A good range holds about 80% of actual values (P10-P90). "
                "Calibration: each window's range is widened or narrowed using only the errors of the "
                "16 days before it. Quantiles are sorted so they never cross.",
                "![coverage and an example](figures/intervals.png)",
                "## Coverage by window (target 0.80, accepted 0.75 to 0.85)",
                markdown_table(windows),
                f"**{passed} of {len(windows)} windows are inside the accepted band after calibration.** "
                "Widths are in units. `adjustment_q` is on the log scale; negative means narrowed.",
                f"Middle forecast (P50) mean RMSLE: {middle:.3f}.",
                "## Live series by promotion (all windows)",
                markdown_table(coverage_summary(live, "promotion")),
                "## Live series by typical size",
                markdown_table(coverage_summary(live, "size")),
                "## Live series by product family (lowest coverage first)",
                markdown_table(families),
                "## Limits",
                "- Coverage is an average. Single families or days can be far from 80%, see above.\n"
                "- Big sellers and promotion rows are covered less well than the rest (see the tables): "
                "do not read their ranges as a true 80%.\n"
                "- Some quantile models stopped at or near the max_rounds limit, so more trees "
                "might change them a little.\n"
                "- Calibration assumes the next 16 days behave like the previous 16. A sudden change "
                "(a new season, a disaster) can break that.\n"
                "- Dead series are forecast 0 with no range; they count as covered when they sell nothing.",
            ]
        )
        + "\n"
    )


def _log(params: dict, calibrated: pd.DataFrame) -> None:
    import mlflow

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("retailsense")
    with mlflow.start_run(run_name="quantile - P10 P50 P90"):
        mlflow.log_params(params)
        coverage = coverage_summary(calibrated, "window")["coverage"]
        for start, value in coverage.items():
            mlflow.log_metric(f"coverage_{start:%m_%d}", value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--out", type=Path, default=Path("reports/intervals.md"))
    args = parser.parse_args()

    config = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    base, training = config["lightgbm"], config["training"]
    sales = pd.read_parquet(args.data_dir / "train.parquet")
    features = pd.read_parquet(args.data_dir / "features.parquet")
    starts = [CALIBRATION_START, *WINDOW_STARTS]

    def quantile_model(alpha):
        params = base | {"objective": "quantile", "alpha": alpha, "metric": "quantile"}
        return LightGBMForecaster(features, params, training["max_rounds"], training["early_stopping"])

    pieces = []
    for start in starts:
        began = time.perf_counter()
        models = {name: quantile_model(alpha) for name, alpha in QUANTILES.items()}
        pieces.append(predict_quantiles(models, sales, [start]))
        rounds = {name: model.fits[-1]["rounds"] for name, model in models.items()}
        print(f"{start.date()}: {time.perf_counter() - began:,.0f}s, trees {rounds}", flush=True)
    raw = pd.concat(pieces, ignore_index=True)
    # Saved before calibrating, so the report can be rebuilt without retraining.
    raw.to_parquet(args.data_dir / "quantile_raw.parquet", index=False)

    calibrated, adjustments = calibrate(raw, starts)
    calibrated.to_parquet(args.data_dir / "quantile_predictions.parquet", index=False)
    _plot(raw, calibrated, args.out.parent / "figures" / "intervals.png")
    text = _report(raw, calibrated, adjustments)
    args.out.write_text(text, encoding="utf-8")
    _log(base, calibrated)
    coverage = coverage_summary(calibrated, "window")["coverage"]
    named = {f"coverage_{start:%m_%d}": value for start, value in coverage.items()}
    write_metrics(Path("metrics/intervals.json"), named)
    print(text.split("## Live series by promotion")[0])


if __name__ == "__main__":
    main()
