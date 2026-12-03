"""Data checks, tested on tiny made-up frames with answers worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from retailsense.data.validate import (
    check_integrity,
    effective_holidays,
    missing_dates,
    oil_daily,
    series_status,
)


def make_train(sales_by_series, start="2017-01-01"):
    """{(store, family): [sales per day]} -> long table like train.parquet."""
    rows = []
    for (store, family), values in sales_by_series.items():
        for date, sales in zip(pd.date_range(start, periods=len(values)), values, strict=True):
            rows.append((date, store, family, float(sales), 0))
    return pd.DataFrame(rows, columns=["date", "store_nbr", "family", "sales", "onpromotion"])


def test_clean_data_passes_integrity_check():
    check_integrity(make_train({(1, "A"): [1, 0], (2, "A"): [3, 4]}))


@pytest.mark.parametrize(
    ("break_it", "message"),
    [
        (lambda t: pd.concat([t, t.iloc[[0]]]), "duplicate"),
        (lambda t: t.assign(sales=[-1.0, 2.0]), "negative"),
        (lambda t: t.assign(sales=[np.nan, 2.0]), "missing values"),
        (lambda t: t.drop(columns="sales"), "missing columns"),
    ],
)
def test_integrity_check_names_the_problem(break_it, message):
    train = make_train({(1, "A"): [1, 2]})

    with pytest.raises(ValueError, match=message):
        check_integrity(break_it(train))


def test_missing_dates_lists_gaps_in_the_calendar():
    dates = pd.to_datetime(["2016-12-24", "2016-12-26", "2016-12-26", "2016-12-27"])

    assert missing_dates(dates).tolist() == [pd.Timestamp("2016-12-25")]


def test_series_status_separates_active_dead_and_never_sold():
    train = make_train(
        {
            (1, "ACTIVE"): [5, 0, 0, 1],  # sold on the last day
            (1, "DEAD"): [5, 0, 0, 0],  # last 3 days are zero
            (1, "NEVER"): [0, 0, 0, 0],
            (1, "EDGE"): [0, 5, 0, 0],  # only the last 2 days are zero -> still active
        }
    )

    status = series_status(train, as_of="2017-01-04", dead_days=3)

    by_family = status.set_index("family")
    assert by_family["status"].to_dict() == {
        "ACTIVE": "active",
        "DEAD": "dead",
        "NEVER": "never_sold",
        "EDGE": "active",
    }
    assert by_family.loc["EDGE", "first_sale"] == pd.Timestamp("2017-01-02")
    assert pd.isna(by_family.loc["NEVER", "first_sale"])


def test_series_status_never_looks_after_the_as_of_date():
    # The series comes back on day 5, but on day 4 we could not have known that.
    train = make_train({(1, "A"): [5, 0, 0, 0, 9]})

    status = series_status(train, as_of="2017-01-04", dead_days=3)

    assert status["status"].tolist() == ["dead"]
    assert status["last_sale"].tolist() == [pd.Timestamp("2017-01-01")]


def test_transferred_holiday_moves_to_its_new_date():
    holidays = pd.DataFrame(
        {
            "date": pd.to_datetime(["2012-10-09", "2012-10-12", "2013-01-05", "2013-05-12"]),
            "type": ["Holiday", "Transfer", "Work Day", "Event"],
            "locale": ["National"] * 4,
            "locale_name": ["Ecuador"] * 4,
            "description": ["Guayaquil", "Traslado Guayaquil", "Recupero", "Dia de la Madre"],
            "transferred": [True, False, False, False],
        }
    )

    result = effective_holidays(holidays).set_index("date")

    assert pd.Timestamp("2012-10-09") not in result.index  # it was a normal working day
    assert result["is_day_off"].to_dict() == {
        pd.Timestamp("2012-10-12"): True,
        pd.Timestamp("2013-01-05"): False,
        pd.Timestamp("2013-05-12"): False,
    }


def test_oil_daily_fills_gaps_only_from_the_past():
    dates = pd.to_datetime(["2013-01-01", "2013-01-02", "2013-01-05"])
    oil = pd.DataFrame({"date": dates, "dcoilwtico": [np.nan, 93.0, 95.0]})

    result = oil_daily(oil, "2013-01-01", "2013-01-05")

    assert len(result) == 5
    assert np.isnan(result.iloc[0])  # nothing earlier to copy; never borrow from the future
    assert result.iloc[1:].tolist() == [93.0, 93.0, 93.0, 95.0]
