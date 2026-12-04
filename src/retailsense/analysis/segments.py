"""ABC (how much sells) and XYZ (how steady it is) segments, with accuracy and stock results for each.

Run:  python -m retailsense.analysis.segments   (writes reports/abc_xyz.md)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from retailsense.data.validate import KEYS
from retailsense.decision.simulate import Shop
from retailsense.models.baselines import markdown_table
from retailsense.models.evaluate import WINDOW_STARTS, rmsle

WEEKS = 52
ABC_CUTS = (0.80, 0.95)  # A: the biggest series up to 80% of units, B: up to 95%, C: the rest
XYZ_CUTS = (0.5, 1.0)  # coefficient of variation of weekly units
MIN_WEEKS = 8


def weekly_units(sales: pd.DataFrame, end, weeks: int = WEEKS) -> pd.DataFrame:
    """Units per week (rows) and series (columns) for the `weeks` full weeks before `end`."""
    end = pd.Timestamp(end)
    days = pd.date_range(end=end - pd.Timedelta(days=1), periods=7 * weeks)
    recent = sales[sales["date"].between(days[0], days[-1])].astype({"family": str})
    daily = recent.pivot(index="date", columns=KEYS, values="sales").reindex(days).fillna(0.0)
    return daily.groupby(np.arange(len(daily)) // 7).sum()


def segment_series(weekly: pd.DataFrame) -> pd.DataFrame:
    """One row per series: units, share, variation, ABC, XYZ and the combined segment."""
    units = weekly.sum()
    share = units / units.sum()
    ranked = share.sort_values(ascending=False, kind="stable")
    before = ranked.cumsum() - ranked  # share held by all bigger series
    sold = ranked > 0
    labels = np.select([sold & (before < ABC_CUTS[0]), sold & (before < ABC_CUTS[1])], ["A", "B"], "C")
    abc = pd.Series(labels, index=ranked.index)

    started = weekly.where((weekly > 0).cummax())  # weeks before the first sale do not count
    cv = (started.std(ddof=0) / started.mean()).round(6)
    cv = cv.where(started.count() >= MIN_WEEKS)

    table = pd.DataFrame({"units": units, "share": share, "cv": cv})
    table["abc"] = abc.reindex(table.index)
    table["xyz"] = np.select([cv <= XYZ_CUTS[0], cv <= XYZ_CUTS[1]], ["X", "Y"], "Z")
    table["segment"] = table["abc"] + table["xyz"]
    return table


def shares(table: pd.DataFrame) -> pd.DataFrame:
    """Number of series, share of series and share of units in each segment."""
    grouped = table.groupby("segment")
    result = pd.DataFrame({"series": grouped.size(), "units_share": grouped["share"].sum()})
    result.insert(1, "series_share", result["series"] / len(table))
    return result


def accuracy_by(predictions: pd.DataFrame, table: pd.DataFrame, column: str) -> pd.DataFrame:
    """Forecast error, bias and range coverage for each value of a segment column."""
    rows = predictions.astype({"family": str}).merge(
        table[[column]], left_on=KEYS, right_index=True, how="left", validate="many_to_one"
    )
    result = {}
    for name, part in rows.groupby(column):
        sold = part["sales"].sum()
        result[name] = {
            "wape": (part["p50"] - part["sales"]).abs().sum() / sold if sold else np.nan,
            "bias": (part["p50"].sum() - sold) / sold if sold else np.nan,
            "rmsle": rmsle(part["sales"], part["p50"]),
            "coverage": part["sales"].between(part["p10"], part["p90"]).mean(),
        }
    return pd.DataFrame(result).T.rename_axis(column)


def policy_by(shop: Shop, table: pd.DataFrame, column: str, settings: dict) -> pd.DataFrame:
    """The Task 9 stock simulation for each segment, both rules."""
    lead = settings["lead_time"]
    holding, stockout = settings["holding_cost"], settings["stockout_cost"]
    smart = shop.smart(lead, settings["safety_multiplier"])
    # The naive rule's best buffer over all series, chosen as in Task 9.
    buffer = min(
        settings["naive_buffers"],
        key=lambda b: shop.score(shop.naive(lead, b), lead, holding, stockout)["total_cost"],
    )
    naive = shop.naive(lead, buffer)
    labels = table.loc[shop.series, column].to_numpy()

    result = {}
    for name in sorted(set(labels)):
        columns = np.flatnonzero(labels == name)
        forecast = shop.score(smart, lead, holding, stockout, columns)
        simple = shop.score(naive, lead, holding, stockout, columns)
        result[name] = {
            "series": f"{len(columns)}",
            "fill_rate": forecast["fill_rate"],
            "naive_fill_rate": simple["fill_rate"],
            "stockout_rate": forecast["stockout_rate"],
            "naive_stockout_rate": simple["stockout_rate"],
            "days_of_cover": forecast["days_of_cover"],
            "naive_days_of_cover": simple["days_of_cover"],
            "cost_saved_percent": 100 * (1 - forecast["total_cost"] / simple["total_cost"]),
        }
    return pd.DataFrame(result).T.rename_axis(column)


def _text(frame: pd.DataFrame) -> str:
    return markdown_table(frame.astype(object).where(frame.notna(), "-"))


def report(table: pd.DataFrame, predictions: pd.DataFrame, shop: Shop, settings: dict, end) -> str:
    summary = shares(table)
    summary["series"] = summary["series"].astype(str)
    sections = [
        "# ABC / XYZ segments",
        "Built by `python -m retailsense.analysis.segments`. One segment per store-and-family series.",
        "## Rules",
        f"- Segments use the {WEEKS} weeks before {end:%Y-%m-%d} only, so they were known before "
        "the scored days.\n"
        "- **ABC is by units sold, not revenue or profit:** the data has no prices. A cheap "
        "high-volume product ranks above an expensive slow one.\n"
        f"- A: biggest series making up the first {ABC_CUTS[0]:.0%} of units; B: up to "
        f"{ABC_CUTS[1]:.0%}; C: the rest, including series that sold nothing.\n"
        f"- XYZ: spread of weekly units divided by their average, counted from the first sale. "
        f"X up to {XYZ_CUTS[0]}, Y up to {XYZ_CUTS[1]}, Z above that or fewer than {MIN_WEEKS} "
        "weeks of history.\n"
        "- Units mix items and weights.",
        f"## Segments ({len(table):,} series)",
        markdown_table(summary),
    ]
    for column, title in [("abc", "ABC"), ("xyz", "XYZ"), ("segment", "combined segment")]:
        sections += [
            f"## Forecast accuracy by {title}",
            _text(accuracy_by(predictions, table, column)),
            f"## Stock simulation by {title} (assumed costs, see replenishment.md)",
            _text(policy_by(shop, table, column, settings)),
        ]
    sections += [
        "## Reading these",
        "- WAPE: total error as a share of units sold. Bias: positive means forecasting too much. "
        "Coverage: share of actual values inside P10-P90 (target 0.80).\n"
        "- Accuracy covers every series; the simulation only those live in all three windows.\n"
        "- Small segments rest on few series: do not read much into them.",
    ]
    return "\n\n".join(sections) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--out", type=Path, default=Path("reports/abc_xyz.md"))
    args = parser.parse_args()

    settings = yaml.safe_load(args.params.read_text(encoding="utf-8"))["replenishment"]
    sales = pd.read_parquet(args.data_dir / "train.parquet")
    predictions = pd.read_parquet(args.data_dir / "quantile_predictions.parquet")
    end = WINDOW_STARTS[0]
    table = segment_series(weekly_units(sales, end))
    shop = Shop(predictions, sales, settings["naive_lookback"])
    text = report(table, predictions, shop, settings, end)
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
