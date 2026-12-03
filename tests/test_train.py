"""LightGBM wrapper tests on tiny synthetic data (fast; no real files)."""

import numpy as np
import pandas as pd
import pytest

from retailsense.features.build import build_features
from retailsense.models.evaluate import WINDOW_STARTS, split_window
from retailsense.models.train import SELECTION_STARTS, LightGBMForecaster, training_rows

START = pd.Timestamp("2017-01-01")
PARAMS = {"objective": "regression", "learning_rate": 0.1, "num_leaves": 15, "min_data_in_leaf": 5,
          "seed": 7, "deterministic": True, "force_row_wise": True, "num_threads": 1, "verbosity": -1}
STORES = pd.DataFrame(
    {"store_nbr": [1], "city": ["Quito"], "state": ["Pichincha"], "type": ["D"], "cluster": [13]}
)
HOLIDAYS = pd.DataFrame(
    {"date": pd.to_datetime([]), "type": [], "locale": [], "locale_name": [],
     "description": pd.Series(dtype=str), "transferred": pd.Series(dtype=bool)}
)


def day(n):
    return START + pd.Timedelta(days=n)


def make_sales(days=140):
    rng = np.random.default_rng(0)
    return pd.concat(
        [
            pd.DataFrame(
                {"date": [day(n) for n in range(days)], "store_nbr": 1, "family": family,
                 "sales": level * rng.uniform(0.9, 1.1, days), "onpromotion": 0}
            )
            for family, level in [("A", 10.0), ("B", 100.0)]
        ],
        ignore_index=True,
    )


def features_of(sales):
    oil = pd.DataFrame({"date": sales["date"].unique(), "dcoilwtico": 50.0})
    return build_features(sales, STORES, HOLIDAYS, oil)


def forecaster(features, **options):
    return LightGBMForecaster(features, PARAMS, max_rounds=60, early_stopping=10, **options)


def test_forecasts_are_positive_follow_row_order_and_learn_the_level():
    sales = make_sales()
    history, future, _ = split_window(sales, day(120))
    shuffled = future.sample(frac=1, random_state=1)

    predicted = forecaster(features_of(sales))(history, shuffled)

    assert (predicted >= 0).all()
    expected = np.where(shuffled["family"] == "A", 10.0, 100.0)
    assert np.abs(predicted / expected - 1).max() < 0.2  # back in units, not in log units


def test_sales_from_the_window_onwards_cannot_change_the_forecast():
    sales = make_sales()
    changed = sales.copy()
    changed.loc[changed["date"] >= day(120), "sales"] = 5000.0
    history, future, _ = split_window(sales, day(120))

    before = forecaster(features_of(sales))(history, future)
    after = forecaster(features_of(changed))(history, future)

    np.testing.assert_array_equal(before, after)


def test_the_same_seed_gives_the_same_forecast():
    sales = make_sales()
    features = features_of(sales)
    history, future, _ = split_window(sales, day(120))

    first = forecaster(features)(history, future)

    np.testing.assert_array_equal(first, forecaster(features)(history, future))


def test_number_of_rounds_is_chosen_on_the_16_days_before_the_window():
    sales = make_sales()
    model = forecaster(features_of(sales))
    history, future, _ = split_window(sales, day(120))

    model(history, future)

    assert model.fits[-1]["validation"] == (day(104), day(119))
    assert 1 <= model.fits[-1]["rounds"] <= 60


def test_training_rows_respect_the_start_date_the_window_and_the_trainable_flag():
    features = features_of(make_sales())
    features.loc[features["date"] == day(90), "trainable"] = False

    rows = training_rows(features, before=day(100), train_start=day(80))

    assert (rows["date"].min(), rows["date"].max()) == (day(80), day(99))
    assert day(90) not in set(rows["date"])


def test_missing_feature_rows_are_an_error_not_a_silent_blank():
    sales = make_sales()
    history, future, _ = split_window(sales, day(120))
    features = features_of(sales)

    with pytest.raises(ValueError, match="no features"):
        forecaster(features[features["date"] != day(125)])(history, future)


def test_choices_are_made_only_on_windows_before_the_scoring_windows():
    last_selection_day = max(SELECTION_STARTS) + pd.Timedelta(days=15)

    assert last_selection_day < min(WINDOW_STARTS)
