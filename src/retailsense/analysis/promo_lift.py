"""How much do promotions lift sales? Fixed-effects regression on log1p(sales), with a placebo test.

Run:  python -m retailsense.analysis.promo_lift   (writes reports/promo_lift.md)

Each "fixed effect" removes everything shared by a group, so promotion days are compared only
with otherwise similar days.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from retailsense.models.baselines import markdown_table

START = "2015-06-01"  # earlier months hold near-empty blocks for some families (see eda.md)
EARLIER_START = "2014-04-01"  # first month with any promotion recorded
LEAD_DAYS = 7
PLACEBO_LIMIT = 0.2  # passes if the future-promotion effect is under this share of the real one
TOP_FAMILIES = 10

# Main model: each store-family has its own level per weekday and per month,
# and each family has its own level on each date (seasonal surges, national holidays, paydays).
MAIN = [["series", "weekday"], ["family", "date"], ["series", "month"]]
SIMPLE = [["series"], ["date"]]  # store-family and date effects only
CONTROLS = ["regional_holiday", "local_holiday"]


def prepare(frame: pd.DataFrame, start) -> pd.DataFrame:
    """Rows from `start` with real demand and a known promotion flag a week later."""
    columns = ["date", "store_nbr", "family", "sales", "onpromotion", "trainable", *CONTROLS]
    data = frame.loc[frame["date"] >= pd.Timestamp(start), columns].astype({"family": str})
    keys = ["date", "store_nbr", "family"]
    later = data[[*keys, "onpromotion"]].assign(date=data["date"] - pd.Timedelta(days=LEAD_DAYS))
    ahead = later.pop("onpromotion")
    later["future_promo"] = (ahead > 0).astype("int8")
    later["future_items"] = np.log2(1 + ahead.astype(float))
    data = data.merge(later, on=keys, how="left", validate="one_to_one")
    data = data[data["trainable"] & data["sales"].notna() & data["future_promo"].notna()].copy()

    data["y"] = np.log1p(data["sales"].astype(float))
    data["promo"] = (data["onpromotion"] > 0).astype("int8")
    data["items"] = np.log2(1 + data["onpromotion"].astype(float))  # +1 = items doubled
    data["future_promo"] = data["future_promo"].astype("int8")
    data["series"] = data.groupby(["store_nbr", "family"], observed=True).ngroup()
    data["weekday"] = data["date"].dt.day_of_week
    data["month"] = data["date"].dt.year * 12 + data["date"].dt.month
    return data.drop(columns=["sales", "onpromotion", "trainable"]).reset_index(drop=True)


def demean(values: np.ndarray, groups: list, tol: float = 1e-7, max_rounds: int = 1000) -> np.ndarray:
    """Remove every group's average, one grouping after another, until nothing changes."""
    result = np.array(values, dtype=float)
    sizes = [np.bincount(codes) for codes in groups]
    for _ in range(max_rounds):
        largest = 0.0
        for codes, size in zip(groups, sizes, strict=True):
            for column in range(result.shape[1]):
                means = np.bincount(codes, weights=result[:, column]) / np.maximum(size, 1)
                result[:, column] -= means[codes]
                largest = max(largest, float(np.abs(means).max()))
        if largest < tol:
            return result
    raise RuntimeError(f"demeaning did not settle after {max_rounds} rounds")


def estimate(data: pd.DataFrame, treatments: list, absorb: list) -> pd.DataFrame:
    """Percent effect of each treatment with a 95% interval, errors clustered by series."""
    groups = [data.groupby(names, observed=True).ngroup().to_numpy() for names in absorb]
    names = [*treatments, *CONTROLS]
    cleaned = demean(data[["y", *names]].to_numpy(dtype=float), groups)
    y, x = cleaned[:, 0], cleaned[:, 1:]

    inverse = np.linalg.pinv(x.T @ x)  # pinv: a control can be constant within a subset
    beta = inverse @ (x.T @ y)
    residual = y - x @ beta
    _, cluster = np.unique(data["series"].to_numpy(), return_inverse=True)
    count = cluster.max() + 1
    scores = np.column_stack([np.bincount(cluster, weights=x[:, i] * residual) for i in range(x.shape[1])])
    variance = inverse @ (scores.T @ scores) @ inverse * count / (count - 1)
    error = np.sqrt(np.diag(variance))

    k = len(treatments)
    result = pd.DataFrame({"coef": beta[:k], "se": error[:k]}, index=treatments)
    result["lift"] = 100 * np.expm1(result["coef"])
    result["low"] = 100 * np.expm1(result["coef"] - 1.96 * result["se"])
    result["high"] = 100 * np.expm1(result["coef"] + 1.96 * result["se"])
    return result


def placebo_verdict(result: pd.DataFrame) -> str:
    """Does next week's promotion "affect" today? It should not."""
    real, fake = result["lift"].iloc[0], result["lift"].iloc[1]
    numbers = f"future-promotion effect {fake:+.1f}% against {real:+.1f}% for today's promotion"
    if abs(fake) < PLACEBO_LIMIT * abs(real):
        return f"passes: {numbers}"
    return f"fails: {numbers}, so part of the estimate is probably not caused by the promotion"


def study(data: pd.DataFrame, absorb: list, treatment: str = "promo") -> dict:
    """The effect estimate and its placebo version on the same rows."""
    main = estimate(data, [treatment], absorb).loc[treatment]
    both = estimate(data, [treatment, f"future_{treatment}"], absorb)
    return {
        "lift_percent": main["lift"],
        "ci_low": main["low"],
        "ci_high": main["high"],
        "placebo_percent": both["lift"].iloc[1],
        "placebo": placebo_verdict(both).split(":")[0],
        "rows": f"{len(data):,}",
    }


def raw_lift(data: pd.DataFrame) -> float:
    """The naive comparison: within each series, promotion days against all other days."""
    means = data.groupby(["series", "promo"])["y"].mean().unstack().dropna()
    return float(100 * np.expm1((means[1] - means[0]).mean()))


def top_families(features: pd.DataFrame, start, n: int = TOP_FAMILIES) -> list:
    recent = features[features["date"] >= pd.Timestamp(start)]
    units = recent.groupby("family", observed=True)["sales"].sum()
    return [str(name) for name in units.sort_values(ascending=False).head(n).index]


def report(features: pd.DataFrame, start=START, earlier=EARLIER_START) -> str:
    data = prepare(features, start)
    overall = study(data, MAIN)
    specs = {
        f"main model, from {start}": overall,
        f"store-family and date effects only, from {start}": study(data, SIMPLE),
        f"main model, from {earlier}": study(prepare(features, earlier), MAIN),
    }
    families = {
        name: study(data[data["family"] == name], MAIN) for name in top_families(features, start)
    }
    families = pd.DataFrame(families).T.rename_axis("family")
    families = families.sort_values("lift_percent", ascending=False)

    on_promo = data.groupby("family")["promo"].mean()
    families.insert(0, "days_on_promo_percent", 100 * on_promo[families.index])
    doubled = {n: study(data[data["family"] == n], MAIN, "items") for n in families.index}
    doubled = {"all families": study(data, MAIN, "items")} | doubled
    doubled = pd.DataFrame(doubled).T.rename_axis("family")
    passed = int((families["placebo"] == "passes").sum())
    low = min(s["lift_percent"] for s in specs.values())
    high = max(s["lift_percent"] for s in specs.values())
    verdict = placebo_verdict(estimate(data, ["promo", "future_promo"], MAIN))
    if verdict.startswith("passes"):
        claim = (
            f"On days with at least one item on promotion, a store sold about "
            f"**{overall['lift_percent']:.0f}% more** of that family than on comparable days "
            f"(95% interval {overall['ci_low']:.1f}% to {overall['ci_high']:.1f}%). "
            "The placebo test found no large problem."
        )
    else:
        claim = (
            f"Promotion days sold about {overall['lift_percent']:.0f}% more than comparable days, "
            "but **the placebo test failed**, so treat this as an association, not a proven effect."
        )

    return (
        "\n\n".join(
            [
                "# Promotion lift",
                "Built by `python -m retailsense.analysis.promo_lift`.",
                "## Conclusion",
                claim + f" Across the model choices below the figure ranges from {low:.0f}% to "
                f"{high:.0f}%. **This does not describe the biggest families:** the {len(families)} that "
                f"sell most show only {families.lift_percent.min():.1f}% to "
                f"{families.lift_percent.max():.1f}%, and several are on promotion nearly every day, "
                f"leaving few normal days to compare. {passed} of them pass the placebo test.",
                "## Method",
                "- Outcome: log of (sales + 1). Treatment: any item of the family on promotion that day.\n"
                "- Main model removes: each store-family's level for each weekday and for each month, "
                "each family's level on each date, and local and regional holidays.\n"
                "- Intervals: 95%, errors clustered by store-family.\n"
                f"- Placebo: add 'on promotion {LEAD_DAYS} days later' to the model. It cannot cause "
                f"today's sales. Rule fixed in advance: passes if under {PLACEBO_LIMIT:.0%} of the real "
                "effect in size.",
                "## Why not just compare promotion days with other days",
                f"Within each series, promotion days sell **{raw_lift(data):.0f}%** more than other days. "
                "That mixes the promotion with season, weekday and growth.",
                "## Overall, under different choices",
                markdown_table(pd.DataFrame(specs).T.rename_axis("model")),
                f"Placebo for the main model {verdict}.",
                f"## The {len(families)} families that sell most (main model)",
                markdown_table(families),
                "## Second measure: doubling the number of items on promotion",
                "Added after seeing the yes/no results above, so treat it as exploratory. "
                "`lift_percent` is the change in sales when (1 + items on promotion) doubles.",
                markdown_table(doubled),
                "## Limits",
                "- Promotions were chosen by the retailer, not at random. This is an adjusted "
                "association; only an experiment would prove cause.\n"
                "- No prices or discount depth: one number covers very different offers.\n"
                "- It does not measure sales taken from other products or from later days, so it is "
                "not the extra profit of a promotion.\n"
                "- The percentage is on sales + 1, which overstates changes for very small sellers.\n"
                "- Stores are treated as independent beyond what the date effects remove.",
            ]
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("reports/promo_lift.md"))
    args = parser.parse_args()

    text = report(pd.read_parquet(args.data_dir / "features.parquet"))
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
