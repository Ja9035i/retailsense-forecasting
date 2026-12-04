"""SHAP explanations: additivity, plain-word drivers and clear errors, on a tiny planted model."""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from retailsense.features.build import FEATURES
from retailsense.models.explain import Explainer, contributions, describe, global_importance
from retailsense.models.train import CATEGORICAL

DATES = pd.date_range("2017-01-01", periods=200)
TRAIN_END = DATES[183]


@pytest.fixture(scope="module")
def world():
    """Two stores; LIVE sells more on promotion and at weekends, DEAD never sells."""
    rng = np.random.default_rng(0)
    features = pd.MultiIndex.from_product(
        [DATES, [1, 2], ["LIVE", "DEAD"]], names=["date", "store_nbr", "family"]
    ).to_frame(index=False)
    for name in FEATURES:
        if name not in features:
            features[name] = 0.0
    features["city"] = features["state"] = features["type"] = "x"
    features["cluster"] = 1
    features["onpromotion"] = rng.integers(0, 2, len(features))
    features["day_of_week"] = features["date"].dt.day_of_week
    sales = 10 + 30 * features["onpromotion"] + 15 * (features["day_of_week"] >= 5)
    features["sales"] = np.where(features["family"] == "DEAD", 0.0, sales)
    features.loc[features["date"] > TRAIN_END, "sales"] = np.nan

    typed = features.astype({column: "category" for column in CATEGORICAL})
    train = typed[typed["date"] <= TRAIN_END]
    booster = lgb.train(
        {"objective": "regression", "verbosity": -1, "min_data_in_leaf": 5},
        lgb.Dataset(train[FEATURES], label=np.log1p(train["sales"])),
        num_boost_round=60,
    )
    history = features[features["date"] <= TRAIN_END][["date", "store_nbr", "family", "sales"]]
    return Explainer(booster, features, history), booster, typed


def test_contributions_add_up_to_the_models_prediction(world):
    _, booster, typed = world
    rows = typed.tail(20)

    table = contributions(booster, rows)

    assert list(table.columns) == [*FEATURES, "base"]
    np.testing.assert_allclose(table.sum(axis=1), booster.predict(rows[FEATURES]), rtol=1e-9)


def test_explain_gives_five_drivers_that_rebuild_the_forecast(world):
    result = world[0].explain(1, "LIVE", DATES[190])

    assert len(result["drivers"]) == 5
    total = result["base"] + sum(d["contribution"] for d in result["drivers"]) + result["other"]
    assert np.expm1(total) == pytest.approx(result["forecast"])
    sizes = [abs(d["contribution"]) for d in result["drivers"]]
    assert sizes == sorted(sizes, reverse=True)
    assert {"onpromotion", "day_of_week"} <= {d["feature"] for d in result["drivers"]}


def test_drivers_are_written_in_plain_words_with_a_percentage(world):
    result = world[0].explain(1, "LIVE", DATES[190])

    promotion = next(d for d in result["drivers"] if d["feature"] == "onpromotion")
    assert promotion["percent"] == pytest.approx(100 * np.expm1(promotion["contribution"]))
    assert "promotion" in promotion["text"]
    assert promotion["text"].endswith(f"{promotion['percent']:+.0f}%")


def test_describe_uses_everyday_words():
    assert describe("onpromotion", 0) == "no items on promotion"
    assert describe("onpromotion", 3) == "3 items on promotion"
    assert describe("lag_28", 12.4) == "sales on the same weekday 4 weeks earlier (12)"
    assert describe("day_of_week", 5) == "day of week: Saturday"
    assert describe("national_holiday", 0) == "not a national holiday"
    assert describe("lag_16", np.nan) == "sales 16 days earlier (not available)"
    assert all(describe(name, 1) for name in FEATURES)


def test_a_dead_series_is_explained_by_the_zero_rule(world):
    result = world[0].explain(1, "DEAD", DATES[190])

    assert result["forecast"] == 0.0
    assert result["drivers"] == []
    assert "never sold" in result["note"]


@pytest.mark.parametrize(
    ("store", "family", "date", "message"),
    [
        (99, "LIVE", DATES[190], "unknown store 99"),
        (1, "TOYS", DATES[190], "unknown family 'TOYS'"),
        (1, "LIVE", DATES[10], "can only explain forecast dates"),
        (1, "LIVE", pd.Timestamp("2018-01-01"), "can only explain forecast dates"),
    ],
)
def test_bad_requests_get_a_clear_error(world, store, family, date, message):
    with pytest.raises(ValueError, match=message):
        world[0].explain(store, family, date)


def test_global_importance_ranks_the_planted_drivers_first(world):
    _, booster, typed = world
    rows = typed[typed["family"] == "LIVE"]

    ranking = global_importance(contributions(booster, rows))

    assert set(ranking.index[:3]) == {"onpromotion", "day_of_week", "family"}  # LIVE vs DEAD is planted too
    assert ranking["share"].sum() == pytest.approx(1.0)
