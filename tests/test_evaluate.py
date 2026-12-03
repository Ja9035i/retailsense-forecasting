"""Metrics, evaluation windows and baselines, checked against hand-computed answers."""

import numpy as np
import pandas as pd
import pytest

from retailsense.models.baselines import (
    last_value,
    mean_28,
    seasonal_naive,
    weekday_mean_4,
    zero_dead,
)
from retailsense.models.evaluate import WINDOW_STARTS, evaluate, mae, rmsle, split_window, wape

START = pd.Timestamp("2017-01-01")  # a Sunday


def day(n):
    return START + pd.Timedelta(days=n)


def make_sales(series, days=60):
    """{family: function of the day number} for store 1 -> long sales table."""
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "date": [day(n) for n in range(days)],
                    "store_nbr": 1,
                    "family": family,
                    "sales": [float(value(n)) for n in range(days)],
                    "onpromotion": 0,
                }
            )
            for family, value in series.items()
        ],
        ignore_index=True,
    )


def test_metrics_match_hand_computed_values():
    actual = np.array([0.0, np.e - 1])  # log1p -> 0 and 1
    predicted = np.array([0.0, 0.0])

    assert rmsle(actual, predicted) == pytest.approx(np.sqrt(0.5))
    assert mae([10, 20], [12, 14]) == 4
    assert wape([10, 20], [12, 14]) == pytest.approx(8 / 30)
    assert np.isnan(wape([0, 0], [1, 1]))  # nothing sold: a percentage has no meaning


@pytest.mark.parametrize("bad", [[-1.0, 2.0], [np.nan, 2.0], [1.0]])
def test_metrics_reject_unusable_predictions(bad):
    with pytest.raises(ValueError):
        rmsle([1.0, 2.0], bad)


def test_windows_are_three_16_day_blocks_ending_on_the_last_training_day():
    assert [str(s.date()) for s in WINDOW_STARTS] == ["2017-06-29", "2017-07-15", "2017-07-31"]
    assert WINDOW_STARTS[-1] + pd.Timedelta(days=15) == pd.Timestamp("2017-08-15")


def test_split_never_gives_the_model_the_answers():
    sales = make_sales({"A": lambda n: n})

    history, future, actual = split_window(sales, day(30))

    assert history["date"].max() == day(29)
    assert (future["date"].min(), future["date"].max()) == (day(30), day(45))
    assert "sales" not in future.columns
    assert actual.tolist() == list(range(30, 46))


def test_evaluate_scores_any_model_overall_and_per_family():
    sales = make_sales({"A": lambda n: 10, "B": lambda n: 20})
    seen = []

    def always_ten(history, future):
        seen.append((history["date"].max(), list(future.columns)))
        return np.full(len(future), 10.0)

    scores = evaluate(always_ten, sales, [day(20), day(40)])

    assert [latest for latest, _ in seen] == [day(19), day(39)]
    assert all("sales" not in columns for _, columns in seen)
    table = scores.set_index(["window", "family"])
    assert table.loc[(day(20), "A"), "mae"] == 0
    assert table.loc[(day(20), "B"), "mae"] == 10
    assert table.loc[(day(40), "ALL"), "mae"] == 5
    assert table.loc[(day(40), "ALL"), "rows"] == 32


def test_a_window_without_a_full_16_days_is_refused():
    sales = make_sales({"A": lambda n: 1}, days=40)

    with pytest.raises(ValueError, match="16 days"):
        split_window(sales, day(30))


def test_baselines_give_hand_checked_forecasts():
    sales = make_sales({"A": lambda n: n})  # day n sells n; history = days 0..29
    history, future, _ = split_window(sales, day(30))

    assert last_value(history, future)[:3].tolist() == [29, 29, 29]
    # day 30 repeats day 23; day 37 can only use day 23 again (day 30 is unknown)
    naive = seasonal_naive(history, future)
    assert (naive[0], naive[6], naive[7]) == (23, 29, 23)
    assert mean_28(history, future)[0] == 15.5  # days 2..29
    assert weekday_mean_4(history, future)[0] == 12.5  # days 23, 16, 9, 2


def test_baselines_keep_series_apart_and_follow_row_order():
    sales = make_sales({"A": lambda n: 1, "B": lambda n: 100})
    history, future, _ = split_window(sales, day(30))
    shuffled = future.sample(frac=1, random_state=0)

    for model in (last_value, seasonal_naive, mean_28, weekday_mean_4):
        expected = np.where(shuffled["family"] == "A", 1.0, 100.0)
        assert model(history, shuffled).tolist() == expected.tolist()


def test_dead_series_are_forecast_zero_using_only_history():
    sales = make_sales({"LIVE": lambda n: 5, "DEAD": lambda n: 5 if n < 10 or n >= 100 else 0}, days=130)
    history, future, _ = split_window(sales, day(100))  # DEAD silent for 90 days, then returns

    forecast = zero_dead(lambda h, f: np.full(len(f), 7.0))(history, future)

    assert set(forecast[future["family"] == "DEAD"]) == {0.0}
    assert set(forecast[future["family"] == "LIVE"]) == {7.0}


def test_scores_are_also_given_without_dead_series():
    sales = make_sales({"LIVE": lambda n: 10, "DEAD": lambda n: 0}, days=130)

    scores = evaluate(lambda h, f: np.full(len(f), 7.0), sales, [day(100)]).set_index("family")

    assert scores.loc["ALL", "rows"] == 32
    assert scores.loc["ALL_LIVE", "rows"] == 16
    assert scores.loc["ALL_LIVE", "mae"] == 3
