"""SHAP explanations: what pushed a forecast up or down.

Run:  python -m retailsense.models.explain                       (writes reports/explanations.md)
      python -m retailsense.models.explain --store 1 --family BEVERAGES --date 2017-08-20

LightGBM computes exact TreeSHAP values itself (`pred_contrib`). They are on the scale the model
learns, log1p(sales): base value + the 30 contributions = the model's output.
"""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from retailsense.data.validate import series_status
from retailsense.features.build import FEATURES, HORIZON
from retailsense.models.baselines import markdown_table
from retailsense.models.registry import train_final
from retailsense.models.train import CATEGORICAL

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SAMPLE_ROWS = 2000

NUMBERS = {
    "lag_16": "sales 16 days earlier",
    "lag_21": "sales on the same weekday 3 weeks earlier",
    "lag_28": "sales on the same weekday 4 weeks earlier",
    "lag_35": "sales on the same weekday 5 weeks earlier",
    "mean_7": "average daily sales over a recent week",
    "mean_28": "average daily sales over recent 4 weeks",
    "std_28": "how much daily sales varied over recent 4 weeks",
    "oil_price": "oil price 16 days earlier",
}
LABELS = {
    "store_nbr": "store number",
    "family": "product family",
    "city": "city",
    "state": "state",
    "type": "store type",
    "cluster": "store cluster",
    "day_of_month": "day of the month",
    "month": "month",
    "year": "year",
}
FLAGS = {
    "is_payday": "payday",
    "is_day_after_payday": "day after payday",
    "is_new_year": "New Year's Day",
    "is_year_end_eve": "Christmas or New Year's Eve",
    "is_earthquake": "earthquake period",
    "national_holiday": "national holiday",
    "regional_holiday": "regional holiday",
    "local_holiday": "local holiday",
    "work_day": "make-up work day",
    "event": "special event day",
}


def describe(feature: str, value) -> str:
    """One feature and its value in everyday words."""
    if feature in LABELS:
        return f"{LABELS[feature]}: {value}"
    if feature in FLAGS:
        return FLAGS[feature] if value else f"not a {FLAGS[feature]}"
    if pd.isna(value):
        return f"{NUMBERS.get(feature, feature)} (not available)"
    if feature in NUMBERS:
        return f"{NUMBERS[feature]} ({value:,.0f})"
    if feature == "onpromotion":
        return f"{int(value)} items on promotion" if value else "no items on promotion"
    if feature == "promo_share_28":
        return f"promotions on {value:.0%} of the previous 28 days"
    if feature == "day_of_week":
        return f"day of week: {DAYS[int(value)]}"
    raise KeyError(f"no description for feature {feature!r}")


def contributions(booster: lgb.Booster, rows: pd.DataFrame) -> pd.DataFrame:
    """SHAP value of every feature for every row, plus the base value (log1p scale)."""
    values = booster.predict(rows[FEATURES], pred_contrib=True)
    return pd.DataFrame(values, columns=[*FEATURES, "base"], index=rows.index)


def global_importance(table: pd.DataFrame) -> pd.DataFrame:
    """Average size of each feature's push, up or down, biggest first."""
    size = table[FEATURES].abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"mean_abs_shap": size, "share": size / size.sum()}).rename_axis("feature")


class Explainer:
    """Explains forecasts for the dates after the model's training data ends."""

    def __init__(self, booster: lgb.Booster, features: pd.DataFrame, history: pd.DataFrame):
        self.booster = booster
        self.first = history["date"].max() + pd.Timedelta(days=1)
        self.last = min(features["date"].max(), self.first + pd.Timedelta(days=HORIZON - 1))
        # Categories come from the whole table, exactly as during training.
        typed = features.astype({column: "category" for column in CATEGORICAL})
        self.rows = typed[typed["date"].between(self.first, self.last)]
        status = series_status(history, as_of=history["date"].max())
        self.status = {(int(r.store_nbr), str(r.family)): r.status for r in status.itertuples()}

    @classmethod
    def from_parts(cls, booster: lgb.Booster, rows: pd.DataFrame, status: dict) -> "Explainer":
        """From saved forecast rows and series statuses, without the sales history."""
        explainer = cls.__new__(cls)
        explainer.booster = booster
        explainer.rows = rows.astype({column: "category" for column in CATEGORICAL})
        explainer.first, explainer.last = rows["date"].min(), rows["date"].max()
        explainer.status = status
        return explainer

    def explain(self, store: int, family: str, date, top: int = 5) -> dict:
        """The forecast for one store, family and day, with its `top` biggest drivers."""
        date = pd.Timestamp(date)
        if store not in {s for s, _ in self.status}:
            raise ValueError(f"unknown store {store}")
        if family not in {f for _, f in self.status}:
            raise ValueError(f"unknown family {family!r}")
        if not self.first <= date <= self.last:
            raise ValueError(
                f"can only explain forecast dates {self.first:%Y-%m-%d} to {self.last:%Y-%m-%d}, "
                f"not {date:%Y-%m-%d}"
            )
        result = {"store_nbr": store, "family": family, "date": f"{date:%Y-%m-%d}"}
        status = self.status.get((store, family), "never_sold")
        if status != "active":
            reason = "has never sold it" if status == "never_sold" else "has had no sales for 90+ days"
            note = f"Forecast is 0 by rule, not by the model: this store {reason}."
            return result | {"forecast": 0.0, "drivers": [], "note": note}

        chosen = (
            (self.rows["date"] == date)
            & (self.rows["store_nbr"].astype(int) == store)
            & (self.rows["family"].astype(str) == family)
        )
        row = self.rows[chosen]
        if len(row) != 1:
            raise ValueError(f"no features for store {store}, {family!r} on {date:%Y-%m-%d}")

        table = contributions(self.booster, row).iloc[0]
        pushes = table[FEATURES]
        biggest = pushes.abs().sort_values(ascending=False).index[:top]
        drivers = []
        for name in biggest:
            push = float(pushes[name])
            percent = float(100 * np.expm1(push))
            drivers.append(
                {
                    "feature": name,
                    "contribution": push,
                    "percent": percent,
                    "text": f"{describe(name, row[name].iloc[0])}: {percent:+.0f}%",
                }
            )
        return result | {
            "forecast": float(max(np.expm1(table.sum()), 0.0)),
            "base": float(table["base"]),
            "typical": float(np.expm1(table["base"])),
            "drivers": drivers,
            "other": float(pushes.drop(biggest).sum()),
            "note": "Percentages compare with a typical store, family and day. They multiply, "
            "they do not add, and they show what the model used, not what causes sales.",
        }


def as_text(result: dict) -> str:
    lines = [
        f"Store {result['store_nbr']}, {result['family']}, {result['date']}: "
        f"forecast {result['forecast']:,.0f} units"
    ]
    if result["drivers"]:
        lines[0] += f" (typical row: {result['typical']:,.0f})"
        lines += [f"- {driver['text']}" for driver in result["drivers"]]
        lines.append(f"- all other features together: {100 * np.expm1(result['other']):+.0f}%")
    lines.append(result["note"])
    return "\n".join(lines)


def _plot(ranking: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = ranking.head(15)[::-1]
    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.barh(top.index, top["mean_abs_shap"])
    axis.set(title="What moves the forecast most", xlabel="mean |SHAP| on log1p(sales)")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _report(explainer: Explainer) -> str:
    rows = explainer.rows
    keys = zip(rows["store_nbr"].astype(int), rows["family"].astype(str), strict=True)
    live = rows[[explainer.status.get(key) == "active" for key in keys]]
    sample = live.sample(n=min(SAMPLE_ROWS, len(live)), random_state=42)
    table = contributions(explainer.booster, sample)
    gap = float(np.abs(table.sum(axis=1) - explainer.booster.predict(sample[FEATURES])).max())

    ranking = global_importance(table)
    _plot(ranking, Path("reports/figures/explanations.png"))
    places = {name: list(ranking.index).index(name) + 1 for name in ["onpromotion", "day_of_week"]}

    promoted = np.where(sample["onpromotion"] > 0, "on promotion", "no promotion")
    promotion = np.expm1(table["onpromotion"].groupby(promoted).mean()) * 100
    weekday = np.expm1(table["day_of_week"].groupby(sample["day_of_week"].astype(int)).mean()) * 100
    weekday.index = [DAYS[i] for i in weekday.index]

    day = explainer.first + pd.Timedelta(days=4)
    examples = [as_text(explainer.explain(1, family, day)) for family in ["BEVERAGES", "PRODUCE", "BOOKS"]]

    return (
        "\n\n".join(
            [
                "# Why the model predicts what it does (SHAP)",
                "Built by `python -m retailsense.models.explain`. The model is the default LightGBM "
                f"trained on all sales before {explainer.first:%Y-%m-%d}. Numbers below use "
                f"{len(sample):,} live rows of the next {HORIZON} days. Base value plus contributions "
                f"matches the model's output (largest gap {gap:.1e}).",
                "![global importance](figures/explanations.png)",
                "## All features, biggest first",
                markdown_table(ranking),
                f"Sanity check: `onpromotion` ranks {places['onpromotion']} and `day_of_week` ranks "
                f"{places['day_of_week']} of {len(FEATURES)}.",
                "## Average promotion effect (percent)",
                markdown_table(promotion.to_frame("percent")),
                "## Average day-of-week effect (percent)",
                markdown_table(weekday.to_frame("percent")),
                "## Examples",
                *[f"```\n{example}\n```" for example in examples],
                "## Limits",
                "- SHAP explains the model, not the world: a push is not proof of cause.\n"
                "- Related features (the lags and averages) share credit, so each looks smaller than "
                "their combined effect. The weekly pattern is also carried by the same-weekday lags, "
                "not only by `day_of_week`.\n"
                "- Percentages are on sales + 1, so for very small sellers they overstate the change "
                "in units.\n"
                "- Dead series are forecast 0 by a rule, so they have no drivers.",
            ]
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--model", type=Path, default=Path("models/lightgbm.txt"))
    parser.add_argument("--out", type=Path, default=Path("reports/explanations.md"))
    parser.add_argument("--retrain", action="store_true", help="train again even if a model is saved")
    parser.add_argument("--store", type=int)
    parser.add_argument("--family")
    parser.add_argument("--date")
    args = parser.parse_args()
    asked = [args.store, args.family, args.date]
    if any(v is not None for v in asked) and any(v is None for v in asked):
        parser.error("--store, --family and --date go together")

    sales = pd.read_parquet(args.data_dir / "train.parquet")
    features = pd.read_parquet(args.data_dir / "features.parquet")

    if args.retrain or not args.model.exists():
        config = yaml.safe_load(args.params.read_text(encoding="utf-8"))
        future = pd.read_parquet(args.data_dir / "test.parquet")
        model = train_final(sales, features, future, config)
        args.model.parent.mkdir(parents=True, exist_ok=True)
        model.booster.save_model(args.model)
        print(f"trained {model.fits[-1]['rounds']} trees -> {args.model}", flush=True)

    explainer = Explainer(lgb.Booster(model_file=str(args.model)), features, sales)
    if args.store is not None:
        print(as_text(explainer.explain(args.store, args.family, args.date)))
        return
    args.out.write_text(_report(explainer), encoding="utf-8")
    print(args.out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
