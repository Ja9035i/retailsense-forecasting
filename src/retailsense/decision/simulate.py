"""Day-by-day stock simulation: the forecast-based ordering rule against a simple one.

Run:  python -m retailsense.decision.simulate   (writes reports/replenishment.md)

Nothing here is random: the same forecasts and settings always give the same report.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from retailsense.data.validate import KEYS
from retailsense.decision.policy import naive_targets, smart_targets
from retailsense.metrics import write_metrics
from retailsense.models.baselines import markdown_table

SIZE_BINS = [-np.inf, 10, 100, 1000, np.inf]
SIZE_LABELS = ["under 10 a day", "10 to 100", "100 to 1000", "over 1000"]


def simulate(demand: np.ndarray, targets: np.ndarray, lead_time: int) -> dict:
    """Run the shelf for every series at once. `demand` is (days, series).

    Each day: deliveries arrive, customers buy what is there (the rest is lost), then an order
    tops stock plus deliveries on the way up to the target. An order placed after day t arrives
    on the morning of day t + lead_time + 1. Shelves start filled to targets[0].
    """
    days = len(demand)
    stock_now = targets[0].astype(float).copy()
    arrivals = np.zeros((days + lead_time + 1, demand.shape[1]))
    result = {name: np.zeros(demand.shape) for name in ["sold", "lost", "stock", "ordered"]}
    for day in range(days):
        stock_now += arrivals[day]
        sold = np.minimum(stock_now, demand[day])
        stock_now -= sold
        on_the_way = arrivals[day + 1 :].sum(axis=0)
        order = np.maximum(targets[day + 1] - stock_now - on_the_way, 0.0)
        arrivals[day + lead_time + 1] += order
        result["sold"][day] = sold
        result["lost"][day] = demand[day] - sold
        result["stock"][day] = stock_now
        result["ordered"][day] = order
    return result


def kpis(demand: np.ndarray, result: dict, holding_cost: float, stockout_cost: float) -> dict:
    """Fill rate, stock-out rate, days of cover and total cost over all days and series."""
    return {
        "fill_rate": float(result["sold"].sum() / demand.sum()),
        "stockout_rate": float((result["lost"] > 1e-9).mean()),
        "days_of_cover": float(result["stock"].sum() / demand.sum()),
        "total_cost": float(holding_cost * result["stock"].sum() + stockout_cost * result["lost"].sum()),
    }


class Shop:
    """The forecasts and sales of every series that was live in all windows."""

    def __init__(self, forecasts: pd.DataFrame, sales: pd.DataFrame, lookback: int):
        keyed = forecasts.astype({"family": str})
        live = keyed.groupby(KEYS)["live"].all()
        chosen = keyed.merge(live[live].reset_index()[KEYS], on=KEYS)
        wide = chosen.pivot(index="date", columns=KEYS, values=["p50", "p90", "sales"]).sort_index()
        self.series = wide["sales"].columns
        self.demand = wide["sales"].to_numpy(dtype=float)
        window_of = chosen.drop_duplicates("date").set_index("date")["window"].sort_index()
        starts = sorted(window_of.unique())
        self.p50 = [wide["p50"][window_of == start].to_numpy(dtype=float) for start in starts]
        self.p90 = [wide["p90"][window_of == start].to_numpy(dtype=float) for start in starts]

        past = sales.astype({"family": str}).pivot(index="date", columns=KEYS, values="sales")
        past = past.sort_index()[self.series]
        self.history = past.fillna(0.0).to_numpy(dtype=float)
        self.first = past.index.get_loc(wide.index[0])
        before = self.history[self.first - lookback : self.first].mean(axis=0)
        self.size = pd.cut(before, SIZE_BINS, labels=SIZE_LABELS)  # known before the simulation
        self.lookback = lookback

    def smart(self, lead_time: int, k: float) -> np.ndarray:
        return smart_targets(self.p50, self.p90, lead_time + 1, k)

    def naive(self, lead_time: int, buffer: float) -> np.ndarray:
        cover = lead_time + 1 + buffer
        return naive_targets(self.history, self.first, len(self.demand), cover, self.lookback)

    def score(self, targets, lead_time, holding, stockout, columns=slice(None)) -> dict:
        demand = self.demand[:, columns]
        result = simulate(demand, targets[:, columns], lead_time)
        return kpis(demand, result, holding, stockout)


def _plot(smart: pd.DataFrame, naive: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 5))
    for table, label, prefix in [(smart, "forecast rule", "k="), (naive, "naive rule", "+")]:
        axis.plot(table["days_of_cover"], table["fill_rate"], marker="o", label=label)
        for value, row in table.iterrows():
            axis.annotate(f"{prefix}{value:g}", (row["days_of_cover"], row["fill_rate"]), fontsize=8)
    axis.set(
        title="More stock buys fewer lost sales",
        xlabel="average days of stock held (lower is cheaper)",
        ylabel="fill rate (higher is better)",
    )
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def report(shop: Shop, settings: dict, figure: Path) -> str:
    lead = settings["lead_time"]
    holding, stockout = settings["holding_cost"], settings["stockout_cost"]
    k = settings["safety_multiplier"]

    def curves(lead_time, ratio):
        cost = holding * ratio
        smart = {
            v: shop.score(shop.smart(lead_time, v), lead_time, holding, cost)
            for v in settings["safety_options"]
        }
        naive = {
            v: shop.score(shop.naive(lead_time, v), lead_time, holding, cost)
            for v in settings["naive_buffers"]
        }
        return pd.DataFrame(smart).T, pd.DataFrame(naive).T

    def compare(lead_time, ratio):
        smart, naive = curves(lead_time, ratio)
        fixed = smart.loc[k, "total_cost"]
        buffer = naive["total_cost"].idxmin()
        best = naive.loc[buffer, "total_cost"]
        return {
            "forecast_rule_cost": f"{fixed:,.0f}",
            "best_naive_cost": f"{best:,.0f}",
            "best_naive_buffer": f"{buffer:g}",
            "saving_percent": 100 * (best - fixed) / best,
            "best_k_in_hindsight": f"{smart['total_cost'].idxmin():g}",
            "saving_with_best_k": 100 * (best - smart["total_cost"].min()) / best,
            "winner": "forecast rule" if fixed < best else "naive rule",
        }

    smart, naive = curves(lead, stockout / holding)
    _plot(smart, naive, figure)
    headline = pd.concat(
        [
            smart.loc[[k]].rename(index={k: f"forecast rule (k={k:g})"}),
            naive.rename(index=lambda b: f"naive rule (+{b:g} days)"),
        ]
    )
    headline["total_cost"] = headline["total_cost"].map("{:,.0f}".format)

    ratios = pd.DataFrame({r: compare(lead, r) for r in settings["cost_ratios"]}).T
    ratios.index.name = "cost_ratio"
    leads = pd.DataFrame({t: compare(t, stockout / holding) for t in settings["lead_times"]}).T
    leads.index.name = "lead_time"

    main_row = compare(lead, stockout / holding)
    best_buffer = float(main_row["best_naive_buffer"])
    sizes = {}
    for label in SIZE_LABELS:
        columns = np.flatnonzero(np.asarray(shop.size == label))
        rules = [("forecast", shop.smart(lead, k)), ("naive", shop.naive(lead, best_buffer))]
        for name, targets in rules:
            row = shop.score(targets, lead, holding, stockout, columns)
            row["total_cost"] = f"{row['total_cost']:,.0f}"
            sizes[f"{label}, {name}"] = {"series": f"{len(columns)}"} | row

    # Where the smallest sellers lose their sales (a sudden season can dominate).
    small = np.flatnonzero(np.asarray(shop.size == SIZE_LABELS[0]))
    missed = simulate(shop.demand[:, small], shop.smart(lead, k)[:, small], lead)["lost"].sum(axis=0)
    by_family = pd.Series(missed, index=shop.series[small].get_level_values("family"))
    by_family = by_family.groupby(level=0).sum() / by_family.sum()

    lost = [f"{r:g}" for r in ratios.index[ratios["winner"] == "naive rule"]]
    verdict = (
        "The forecast rule (fixed setting) is cheaper at every cost ratio tested."
        if not lost
        else f"The forecast rule with its fixed setting **loses** at cost ratio(s) {', '.join(lost)}."
    )

    return (
        "\n\n".join(
            [
                "# Replenishment: forecast-based ordering against a simple rule",
                "Built by `python -m retailsense.decision.simulate`. **This is a simulation on assumed "
                "costs. It is not money any real shop saved.**",
                "## Assumptions (made up, because the data has none of this)",
                f"- Orders are placed every evening and arrive after {lead} full days.\n"
                f"- Holding one unit overnight costs {holding:g}; losing one unit of sales costs "
                f"{stockout:g}. These are cost units, not currency.\n"
                "- Recorded sales stand in for demand. If a shelf was really empty, true demand was "
                "higher than we see.\n"
                "- A customer who finds nothing leaves (no back-orders). Nothing spoils, shelves are "
                "unlimited, any quantity can be ordered, deliveries are never late.\n"
                "- Shelves start filled to each rule's own first target.\n"
                f"- {len(shop.series):,} series live in all three windows, {len(shop.demand)} days.",
                "## The two rules",
                f"- **Forecast rule:** middle forecast for the next {lead + 1} days plus k x the "
                f"P90-P50 gap. k={k:g} was fixed in `params.yaml` before running this.\n"
                f"- **Naive rule:** average daily sales of the last {settings['naive_lookback']} days x "
                f"({lead + 1} + extra days). It sees sales up to yesterday; the forecasts use sales "
                "at least 16 days old.",
                f"## Results at cost ratio {stockout / holding:g}",
                markdown_table(headline),
                f"Against the **best** naive setting (+{best_buffer:g} days, picked with hindsight), the "
                f"forecast rule saves **{main_row['saving_percent']:.1f}%** of total cost (a negative "
                "number means it costs more).",
                f"![stock against fill rate](figures/{figure.name})",
                "## Sensitivity: stock-out cost / holding cost",
                markdown_table(ratios),
                verdict + " `best_k_in_hindsight` shows what choosing the safety level to suit the "
                "costs could give; it is optimistic because it is picked on the days it is scored.",
                "## Sensitivity: lead time",
                markdown_table(leads),
                "## By typical daily sales",
                markdown_table(pd.DataFrame(sizes).T),
                f"Among sellers {SIZE_LABELS[0]}, {by_family.max():.0%} of the forecast rule's lost "
                f"sales are in {by_family.idxmax()}.",
                "## Limits",
                "- 48 days of one summer. Other seasons may differ.\n"
                f"- The forecast rule's highest fill rate tested is {smart['fill_rate'].max():.3f}; the "
                f"naive rule with a large buffer reaches {naive['fill_rate'].max():.3f}. Where running "
                "out is extremely costly, the naive rule can win.\n"
                "- Units are mixed (items and weights), and every product gets the same costs.\n"
                "- Fresh food spoils; ignoring that favours holding more stock.\n"
                "- The ranges cover big sellers and promotion days less well (see intervals.md), so "
                "their safety stock may be too small.\n"
                "- Days past a forecast window reuse the same weekday a week earlier.",
            ]
        )
        + "\n"
    )


def headline(shop: Shop, settings: dict) -> dict:
    """Cost and fill rate of the forecast rule and of the best naive buffer."""
    lead = settings["lead_time"]
    costs = lead, settings["holding_cost"], settings["stockout_cost"]
    forecast = shop.score(shop.smart(lead, settings["safety_multiplier"]), *costs)
    naive = min(
        (shop.score(shop.naive(lead, b), *costs) for b in settings["naive_buffers"]),
        key=lambda row: row["total_cost"],
    )
    return {
        "forecast_rule_cost": forecast["total_cost"],
        "forecast_rule_fill_rate": forecast["fill_rate"],
        "best_naive_cost": naive["total_cost"],
        "best_naive_fill_rate": naive["fill_rate"],
        "saving_percent": 100 * (1 - forecast["total_cost"] / naive["total_cost"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--out", type=Path, default=Path("reports/replenishment.md"))
    args = parser.parse_args()

    settings = yaml.safe_load(args.params.read_text(encoding="utf-8"))["replenishment"]
    forecasts = pd.read_parquet(args.data_dir / "quantile_predictions.parquet")
    sales = pd.read_parquet(args.data_dir / "train.parquet")
    shop = Shop(forecasts, sales, settings["naive_lookback"])
    text = report(shop, settings, args.out.parent / "figures" / "replenishment.png")
    args.out.write_text(text, encoding="utf-8")
    write_metrics(Path("metrics/replenishment.json"), headline(shop, settings))
    print(text)


if __name__ == "__main__":
    main()
