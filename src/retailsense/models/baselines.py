"""Simple guesses that a real model has to beat.

Run:  python -m retailsense.models.baselines   (writes reports/baselines.md)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from retailsense.data.validate import KEYS, series_status
from retailsense.models.evaluate import evaluate


def _lookup(future: pd.DataFrame, values: pd.Series) -> np.ndarray:
    """Match a per-series (or per-series-and-weekday) table to the rows of `future`, in order."""
    table = values.rename("forecast").reset_index()
    on = [column for column in table.columns if column != "forecast"]
    return future[on].merge(table, on=on, how="left")["forecast"].fillna(0.0).to_numpy()


def _recent(history: pd.DataFrame, days: int) -> pd.DataFrame:
    return history[history["date"] > history["date"].max() - pd.Timedelta(days=days)]


def _with_weekday(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(weekday=frame["date"].dt.day_of_week)


def last_value(history, future):
    """Every day equals the last known day."""
    return _lookup(future, history.sort_values("date").groupby(KEYS, observed=True)["sales"].last())


def seasonal_naive(history, future):
    """Each day equals the latest known day with the same weekday."""
    known = _with_weekday(history.sort_values("date"))
    return _lookup(_with_weekday(future), known.groupby([*KEYS, "weekday"], observed=True)["sales"].last())


def mean_28(history, future):
    """Average of the last 28 days, the same for every day."""
    return _lookup(future, _recent(history, 28).groupby(KEYS, observed=True)["sales"].mean())


def weekday_mean_4(history, future):
    """Average of the same weekday over the last 4 weeks."""
    known = _with_weekday(_recent(history, 28))
    return _lookup(_with_weekday(future), known.groupby([*KEYS, "weekday"], observed=True)["sales"].mean())


BASELINES = {
    "last_value": last_value,
    "seasonal_naive": seasonal_naive,
    "mean_28": mean_28,
    "weekday_mean_4": weekday_mean_4,
}


def zero_dead(model):
    """Wrap a model so that series dead at the forecast date are forecast as 0."""

    def wrapped(history, future):
        status = series_status(history, as_of=future["date"].min() - pd.Timedelta(days=1))
        status = future[KEYS].merge(status[[*KEYS, "status"]], on=KEYS, how="left")["status"]
        dead = status.isin(["dead", "never_sold"]).to_numpy()
        return np.where(dead, 0.0, model(history, future))

    return wrapped


def markdown_table(frame: pd.DataFrame) -> str:
    """Small markdown table; the index becomes the first column."""
    header = [frame.index.name or "", *map(str, frame.columns)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, values in frame.iterrows():
        cells = [v if isinstance(v, str) else f"{v:.3f}" for v in values]
        lines.append("| " + " | ".join([str(name), *cells]) + " |")
    return "\n".join(lines)


def report(scores: pd.DataFrame) -> str:
    """Markdown report from the scores of all baselines (columns: model + evaluate's)."""
    scores = scores.assign(window=scores["window"].dt.strftime("%m-%d"))
    overall = scores[scores["family"] == "ALL"]
    per_window = overall.pivot(index="model", columns="window", values="rmsle")
    summary = overall.groupby("model")[["rmsle", "mae", "wape"]].mean()
    live = scores[scores["family"] == "ALL_LIVE"].groupby("model")["rmsle"].mean()
    summary.insert(1, "rmsle_without_dead", live)
    summary = summary.sort_values("rmsle")
    best = summary.index[0]
    families = scores[~scores["family"].isin(["ALL", "ALL_LIVE"])]
    by_family = families.groupby(["family", "model"])["rmsle"].mean().unstack()[list(summary.index)]
    by_family = by_family.sort_values(best, ascending=False)

    return "\n\n".join(
        [
            "# Baselines",
            "Built by `python -m retailsense.models.baselines`. Three 16-day windows starting "
            "06-29, 07-15 and 07-31 (2017); each model sees only sales before its window. Series dead "
            "at the window start are forecast 0. Lower is better. WAPE 0.150 means a 15% total miss.",
            "## Average of the three windows",
            markdown_table(summary.rename_axis("model")),
            f"**Bar to beat: `{best}`, RMSLE {summary.loc[best, 'rmsle']:.3f}.**",
            "## RMSLE by window",
            markdown_table(per_window.loc[summary.index]),
            "## RMSLE by product family (average of windows, hardest first)",
            markdown_table(by_family.rename_axis("family")),
        ]
    ) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("reports/baselines.md"))
    args = parser.parse_args()

    sales = pd.read_parquet(args.data_dir / "train.parquet")
    scores = pd.concat(
        [evaluate(zero_dead(model), sales).assign(model=name) for name, model in BASELINES.items()],
        ignore_index=True,
    )
    text = report(scores)
    args.out.write_text(text, encoding="utf-8")
    print(text.split("## RMSLE by product family")[0])


if __name__ == "__main__":
    main()
