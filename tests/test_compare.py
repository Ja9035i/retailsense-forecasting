"""Model comparison: ETS, the series sample and the tuning rule, on tiny synthetic data."""

import numpy as np
import pandas as pd
import pytest

from retailsense.models.compare import ets_forecast, sample_series, score_windows, tune
from retailsense.models.evaluate import WINDOW_STARTS, split_window
from retailsense.models.train import SELECTION_STARTS

START = pd.Timestamp("2017-01-01")
WEEK = [10, 12, 11, 13, 15, 30, 25]


def day(n):
    return START + pd.Timedelta(days=n)


def make_sales(series, days=150):
    return pd.concat(
        [
            pd.DataFrame(
                {"date": [day(n) for n in range(days)], "store_nbr": 1, "family": family,
                 "sales": [float(value(n)) for n in range(days)], "onpromotion": 0}
            )
            for family, value in series.items()
        ],
        ignore_index=True,
    )


def test_ets_learns_a_weekly_pattern_per_series_and_follows_row_order():
    sales = make_sales({"A": lambda n: WEEK[n % 7], "B": lambda n: 100})
    history, future, actual = split_window(sales, day(120))
    shuffled = future.sample(frac=1, random_state=0)

    predicted = ets_forecast(history, shuffled)

    expected = pd.Series(actual, index=future.index)[shuffled.index]
    np.testing.assert_allclose(predicted, expected, rtol=0.05)


def test_ets_copes_with_missing_days_and_empty_series():
    sales = make_sales({"A": lambda n: WEEK[n % 7], "ZERO": lambda n: 0})
    sales = sales[sales["date"] != day(60)]
    history, future, _ = split_window(sales, day(120))

    predicted = ets_forecast(history, future)

    assert np.isfinite(predicted).all() and (predicted >= 0).all()
    assert (predicted[future["family"] == "ZERO"] == 0).all()
    first_week = [WEEK[n % 7] for n in range(120, 127)]
    np.testing.assert_allclose(predicted[future["family"] == "A"][:7], first_week, rtol=0.1)


def test_sample_is_repeatable_and_skips_dead_series_using_only_history():
    series = {name: (lambda n: 5) for name in "ABCDE"} | {"DEAD": lambda n: 5 if n < 10 else 0}
    history = make_sales(series)
    history = history[history["date"] < day(120)]

    first = sample_series(history, size=3, seed=1)

    pd.testing.assert_frame_equal(first, sample_series(history, size=3, seed=1))
    assert len(first) == 3
    assert "DEAD" not in set(sample_series(history, size=6, seed=1)["family"])


def test_scores_are_given_per_window_from_saved_predictions():
    predictions = pd.DataFrame({"date": [day(0), day(16)], "sales": [10.0, 10.0], "predicted": [10.0, 5.0]})

    row = score_windows(predictions, [day(0), day(16)])

    assert row["01-01"] == 0
    assert row["01-17"] == pytest.approx(np.log(11) - np.log(6))
    assert row["mean_wape"] == pytest.approx(0.25)


def test_tuning_only_scores_windows_before_the_final_ones():
    asked = []

    def score(name, overrides, starts):
        asked.append(list(starts))
        return {"base": 0.40, "small": 0.38, "big": 0.39}[name]

    best, table = tune({"base": {}, "small": {}, "big": {}}, score)

    assert best == "small"
    assert asked == [SELECTION_STARTS] * 3
    assert max(SELECTION_STARTS) < min(WINDOW_STARTS)
    assert table["mean_rmsle"].to_dict() == {"base": 0.40, "small": 0.38, "big": 0.39}
