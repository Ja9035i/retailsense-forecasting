"""Feature tests on tiny synthetic data. The important ones prove nothing looks into the future."""

import numpy as np
import pandas as pd

from retailsense.features.build import FEATURES, HORIZON, WARMUP_DAYS, build_features

START = pd.Timestamp("2017-01-01")
DAYS = 100


def day(n):
    return START + pd.Timedelta(days=n)


def make_sales(series, days=DAYS):
    """{(store, family): values or a function of the day number} -> long sales table."""
    frames = []
    for (store, family), values in series.items():
        values = [values(n) for n in range(days)] if callable(values) else values
        frames.append(
            pd.DataFrame(
                {
                    "date": [day(n) for n in range(days)],
                    "store_nbr": store,
                    "family": family,
                    "sales": np.array(values, dtype=float),
                    "onpromotion": 0,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


STORES = pd.DataFrame(
    {"store_nbr": [1, 2], "city": ["Quito", "Manta"], "state": ["Pichincha", "Manabi"],
     "type": ["D", "A"], "cluster": [13, 1]}
)


def holiday_table(*rows):
    columns = ["date", "type", "locale", "locale_name", "description", "transferred"]
    table = pd.DataFrame(list(rows), columns=columns)
    table["date"] = pd.to_datetime(table["date"])
    table["transferred"] = table["transferred"].astype(bool)
    return table


def oil_table(price=lambda n: 50.0 + n, days=DAYS):
    dates = [day(n) for n in range(days)]
    return pd.DataFrame({"date": dates, "dcoilwtico": [price(n) for n in range(days)]})


def build(sales, holidays=None, oil=None):
    holidays = holiday_table() if holidays is None else holidays
    oil = oil_table() if oil is None else oil
    return build_features(sales, STORES, holidays, oil)


def row(features, n, store=1, family="A"):
    match = features[
        (features["date"] == day(n)) & (features["store_nbr"] == store) & (features["family"] == family)
    ]
    assert len(match) == 1
    return match.iloc[0]


def test_lags_and_rolling_means_have_hand_checked_values():
    features = build(make_sales({(1, "A"): lambda n: n + 1}))  # day n sells n + 1

    today = row(features, 60)

    assert today["lag_16"] == 45  # day 44
    assert today["lag_28"] == 33  # day 32
    assert today["mean_7"] == 42  # days 38..44 sell 39..45
    assert today["mean_28"] == 31.5  # days 17..44 sell 18..45
    assert today["oil_price"] == 94  # oil on day 44


def test_no_feature_uses_sales_or_oil_newer_than_the_horizon():
    sales = make_sales({(1, "A"): lambda n: n % 9 + 1, (1, "B"): lambda n: n % 5 + 1})
    cutoff = 60
    changed = sales.copy()
    changed.loc[changed["date"] > day(cutoff), "sales"] = 9999.0

    before = build(sales)
    after = build(changed, oil=oil_table(lambda n: 50.0 + n if n <= cutoff else 1.0))

    safe = before["date"] <= day(cutoff + HORIZON)
    pd.testing.assert_frame_equal(before.loc[safe, FEATURES], after.loc[safe, FEATURES])


def test_the_newest_allowed_day_is_actually_used():
    # Guards the test above: if features ignored recent sales it would pass for the wrong reason.
    sales = make_sales({(1, "A"): lambda n: 5})
    changed = sales.copy()
    changed.loc[changed["date"] == day(60), "sales"] = 500.0

    assert row(build(changed), 60 + HORIZON)["lag_16"] == 500


def test_series_never_borrow_values_from_each_other():
    features = build(make_sales({(1, "A"): lambda n: 1, (1, "B"): lambda n: 1000, (2, "A"): lambda n: 7}))

    for store, family, value in [(1, "A", 1), (1, "B", 1000), (2, "A", 7)]:
        today = row(features, 60, store, family)
        columns = ["lag_16", "lag_35", "mean_28", "std_28"]
        assert today[columns].tolist() == [value, value, value, 0]


def test_lags_count_calendar_days_even_when_a_day_is_missing():
    sales = make_sales({(1, "A"): lambda n: n + 1})
    sales = sales[sales["date"] != day(50)]  # like 25 December

    features = build(sales)

    assert row(features, 60)["lag_16"] == 45
    assert np.isnan(row(features, 66)["lag_16"])  # the missing day itself is unknown, not shifted


def test_days_before_launch_and_store_closures_are_not_used():
    sales = make_sales(
        {
            (1, "A"): lambda n: 0 if n == 50 else 10,  # store 1 shut on day 50
            (1, "B"): lambda n: 0 if n < 30 or n == 50 else 4,  # B launches on day 30
        }
    )

    features = build(sales)

    assert not row(features, 50)["trainable"]
    assert np.isnan(row(features, 66)["lag_16"])  # the closed day does not look like low demand
    assert np.isnan(row(features, 44, family="B")["lag_16"])  # day 28: not launched
    assert row(features, 60, family="B")["mean_28"] == 4  # pre-launch zeros are ignored


def test_warmup_rows_are_dropped_and_every_later_row_is_kept():
    sales = make_sales({(1, "A"): lambda n: 1, (2, "A"): lambda n: 2})

    features = build(sales)

    assert len(features) == len(sales) - 2 * WARMUP_DAYS
    assert features["date"].min() == day(WARMUP_DAYS)


def test_future_rows_without_sales_get_features_and_are_not_trainable():
    sales = make_sales({(1, "A"): lambda n: n + 1})
    sales.loc[sales["date"] > day(83), "sales"] = np.nan  # last 16 days are the future

    features = build(sales)

    last = row(features, 99)
    assert last["lag_16"] == 84  # day 83, the last known day
    assert not last["trainable"]
    assert features.loc[features["date"] > day(83), "lag_16"].notna().all()


def test_holidays_reach_only_the_stores_they_apply_to():
    holidays = holiday_table(
        (day(60), "Holiday", "National", "Ecuador", "n", False),
        (day(61), "Holiday", "Local", "Manta", "local", False),
        (day(62), "Holiday", "Regional", "Pichincha", "regional", False),
        (day(63), "Holiday", "National", "Ecuador", "moved away", True),
        (day(64), "Work Day", "National", "Ecuador", "make-up day", False),
    )

    features = build(make_sales({(1, "A"): lambda n: 1, (2, "A"): lambda n: 1}), holidays=holidays)

    flags = ["national_holiday", "local_holiday", "regional_holiday", "work_day"]
    assert row(features, 60, store=1)[flags].tolist() == [1, 0, 0, 0]
    assert row(features, 61, store=2)[flags].tolist() == [0, 1, 0, 0]
    assert row(features, 61, store=1)[flags].tolist() == [0, 0, 0, 0]
    assert row(features, 62, store=1)[flags].tolist() == [0, 0, 1, 0]
    assert row(features, 63, store=1)[flags].tolist() == [0, 0, 0, 0]
    assert row(features, 64, store=1)[flags].tolist() == [0, 0, 0, 1]


def test_calendar_and_promotion_features():
    sales = make_sales({(1, "A"): lambda n: 1})
    sales.loc[sales["date"] >= day(46), "onpromotion"] = 3  # 2017-02-16 onwards

    features = build(sales)

    payday = row(features, 45)  # 2017-02-15
    after = row(features, 46)  # 2017-02-16
    assert (payday["is_payday"], payday["is_day_after_payday"], payday["day_of_week"]) == (1, 0, 2)
    assert (after["is_payday"], after["is_day_after_payday"], after["onpromotion"]) == (0, 1, 3)
    assert row(features, 60)["promo_share_28"] == np.float32(14 / 28)  # days 46..59 of days 32..59
