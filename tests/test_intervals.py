"""Prediction ranges: crossing, calibration and coverage, on small data with known answers."""

import numpy as np
import pandas as pd
import pytest

from retailsense.models.quantile import (
    apply_adjustment,
    calibrate,
    conformal_adjustment,
    coverage_summary,
    fix_crossing,
    predict_quantiles,
)

START = pd.Timestamp("2017-01-01")


def day(n):
    return START + pd.Timedelta(days=n)


def forecasts(actual, low, high, window=None, live=True):
    frame = pd.DataFrame({"sales": np.asarray(actual, dtype=float)})
    frame["p10"], frame["p90"] = low, high
    frame["p50"] = (frame["p10"] + frame["p90"]) / 2
    frame["window"] = window or day(0)
    frame["live"] = live
    return frame


def test_crossed_quantiles_are_put_back_in_order():
    crossed = pd.DataFrame({"p10": [5.0, 1.0], "p50": [3.0, 2.0], "p90": [4.0, 3.0]})

    fixed = fix_crossing(crossed)

    assert fixed.values.tolist() == [[3.0, 4.0, 5.0], [1.0, 2.0, 3.0]]


def test_a_too_narrow_range_is_widened_until_it_covers_the_target():
    rng = np.random.default_rng(0)
    actual = np.expm1(rng.normal(3.0, 0.5, 4000))
    low = high = np.full(4000, np.expm1(3.0))  # a range of zero width

    q = conformal_adjustment(actual, low, high, coverage=0.8)
    widened = apply_adjustment(forecasts(actual, low, high), q)

    inside = widened["sales"].between(widened["p10"], widened["p90"]).mean()
    assert q > 0
    assert inside == pytest.approx(0.8, abs=0.005)


def test_a_too_wide_range_is_narrowed():
    actual = np.expm1(np.linspace(2.0, 4.0, 101))
    low, high = np.zeros(101), np.full(101, np.expm1(10.0))

    assert conformal_adjustment(actual, low, high, coverage=0.8) < 0


def test_adjusted_ranges_stay_ordered_and_never_negative():
    frame = forecasts([1, 1], [0.0, 10.0], [0.5, 12.0])

    for q in (5.0, -5.0):
        result = apply_adjustment(frame, q)
        assert (result["p10"] >= 0).all()
        assert (result["p10"] <= result["p50"]).all() and (result["p50"] <= result["p90"]).all()


def test_each_window_is_calibrated_only_from_the_window_before_it():
    first = forecasts([9.0] * 20, 1.0, 2.0, window=day(0))
    second = forecasts([1.5] * 20, 1.0, 2.0, window=day(16))
    changed = second.assign(sales=500.0)

    result, adjustments = calibrate(pd.concat([first, second]), [day(0), day(16)])
    again, same = calibrate(pd.concat([first, changed]), [day(0), day(16)])

    assert list(adjustments) == [day(16)]  # the first window only calibrates
    assert adjustments == same  # the scored window's own answers play no part
    assert adjustments[day(16)] == pytest.approx(np.log(10) - np.log(3))
    assert set(result["window"]) == {day(16)}
    assert result["p90"].tolist() == again["p90"].tolist()


def test_dead_series_keep_a_zero_range_and_do_not_affect_calibration():
    live = forecasts([9.0] * 20, 1.0, 2.0, window=day(0))
    dead = forecasts([0.0] * 80, 0.0, 0.0, window=day(0), live=False)
    later = forecasts([0.0], 0.0, 0.0, window=day(16), live=False)

    result, adjustments = calibrate(pd.concat([live, dead, later]), [day(0), day(16)])

    assert adjustments[day(16)] == pytest.approx(np.log(10) - np.log(3))
    assert result[["p10", "p50", "p90"]].values.tolist() == [[0.0, 0.0, 0.0]]


def test_coverage_summary_counts_inside_below_and_above():
    frame = forecasts([0, 5, 10, 20], 4.0, 12.0).assign(group=["a", "a", "b", "b"])

    table = coverage_summary(frame, "group")

    assert table.loc["a", ["coverage", "below", "above"]].tolist() == [0.5, 0.5, 0.0]
    assert table.loc["b", ["coverage", "below", "above"]].tolist() == [0.5, 0.0, 0.5]
    assert table.loc["a", "median_width"] == 8.0


def test_predict_quantiles_zeroes_dead_series_and_marks_them():
    sales = pd.DataFrame(
        {"date": [day(n) for n in range(130)] * 2, "store_nbr": 1,
         "family": ["LIVE"] * 130 + ["DEAD"] * 130, "sales": [5.0] * 130 + [0.0] * 130, "onpromotion": 0}
    )
    def always(value):
        return lambda history, future: np.full(len(future), value)

    models = {"p10": always(8.0), "p50": always(6.0), "p90": always(9.0)}  # p10 and p50 cross

    result = predict_quantiles(models, sales, [day(100)])

    live = result[result["family"] == "LIVE"].iloc[0]
    dead = result[result["family"] == "DEAD"].iloc[0]
    assert (live["p10"], live["p50"], live["p90"], live["live"]) == (6.0, 8.0, 9.0, True)
    assert (dead["p10"], dead["p50"], dead["p90"], dead["live"]) == (0.0, 0.0, 0.0, False)
    assert (live["window"], live["sales"]) == (day(100), 5.0)
