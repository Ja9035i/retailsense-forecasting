"""Promotion lift: a known effect must be recovered from deliberately confounded data."""

import numpy as np
import pandas as pd
import pytest

from retailsense.analysis.promo_lift import MAIN, demean, estimate, placebo_verdict, prepare

TRUE_LIFT = 0.20  # promotion multiplies (sales + 1) by exp(0.20)


@pytest.fixture(scope="module")
def data():
    """Promotions are more common in big stores and on good days, as in real shops."""
    rng = np.random.default_rng(0)
    frame = pd.MultiIndex.from_product(
        [pd.date_range("2016-01-01", periods=200), range(1, 21), ["A", "B"]],
        names=["date", "store_nbr", "family"],
    ).to_frame(index=False)
    store = rng.normal(3.0, 1.0, 21)[frame["store_nbr"]]
    day_codes = pd.factorize(frame["date"])[0]
    day = rng.normal(0.0, 0.4, 200)[day_codes]
    chance = 1 / (1 + np.exp(-(store - 3.0 + 3 * day)))
    promo = rng.random(len(frame)) < chance
    log_sales = store + day + TRUE_LIFT * promo + rng.normal(0, 0.1, len(frame))
    frame["sales"] = np.expm1(log_sales)
    frame["onpromotion"] = promo.astype(int) * 3
    frame["trainable"] = True
    frame["regional_holiday"] = 0
    frame["local_holiday"] = 0
    return prepare(frame, "2016-01-01")


def test_demean_removes_both_group_effects():
    first = np.repeat(np.arange(5), 4)
    second = np.tile(np.arange(4), 5)
    values = (first * 10.0 + second)[:, None]

    assert demean(values, [first, second]) == pytest.approx(0, abs=1e-6)


def test_known_lift_is_recovered_although_the_raw_comparison_is_far_off(data):
    on, off = data[data["promo"] == 1], data[data["promo"] == 0]
    raw = on["y"].mean() - off["y"].mean()

    result = estimate(data, ["promo"], MAIN)

    assert raw > 2 * TRUE_LIFT  # the trap is real
    assert result.loc["promo", "coef"] == pytest.approx(TRUE_LIFT, abs=0.01)
    assert result.loc["promo", "lift"] == pytest.approx(100 * np.expm1(result.loc["promo", "coef"]))
    assert result.loc["promo", "low"] < 100 * np.expm1(TRUE_LIFT) < result.loc["promo", "high"]


def test_future_promotions_show_no_effect(data):
    result = estimate(data, ["promo", "future_promo"], MAIN)

    assert result.loc["future_promo", "coef"] == pytest.approx(0, abs=0.01)
    assert placebo_verdict(result).startswith("passes")


def test_a_large_placebo_effect_is_reported_as_a_failure():
    result = pd.DataFrame({"lift": [20.0, 9.0]}, index=["promo", "future_promo"])

    assert placebo_verdict(result).startswith("fails")


def test_prepare_looks_a_calendar_week_ahead_and_drops_unusable_rows():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2016-01-01", "2016-01-08", "2016-01-09", "2015-12-25"]),
            "store_nbr": 1,
            "family": "A",
            "sales": [1.0, 2.0, 3.0, 4.0],
            "onpromotion": [0, 5, 0, 0],
            "trainable": True,
            "regional_holiday": 0,
            "local_holiday": 0,
        }
    )

    result = prepare(frame, "2016-01-01")

    # Only 1 January has a row exactly 7 days later; December is before the start.
    assert result["date"].tolist() == [pd.Timestamp("2016-01-01")]
    assert result[["promo", "future_promo"]].values.tolist() == [[0, 1]]


def test_item_count_measure_recovers_its_own_known_effect(data):
    # 0 or 3 items, so log2(1 + items) is 0 or 2: half the yes/no coefficient per doubling.
    result = estimate(data, ["items", "future_items"], MAIN)

    assert result.loc["items", "coef"] == pytest.approx(TRUE_LIFT / 2, abs=0.005)
    assert placebo_verdict(result).startswith("passes")
