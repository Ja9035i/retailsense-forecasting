"""ABC / XYZ segments on tiny data with known answers."""

import numpy as np
import pandas as pd
import pytest

from retailsense.analysis.segments import accuracy_by, segment_series, shares, weekly_units

END = pd.Timestamp("2017-01-01") + pd.Timedelta(weeks=20)


def sales(**series):
    """One value per week for each named family (spread over the 7 days), store 1."""
    rows = []
    for family, weekly in series.items():
        days = pd.date_range(end=END - pd.Timedelta(days=1), periods=7 * len(weekly))
        daily = np.repeat(np.array(weekly, dtype=float) / 7, 7)
        rows.append(pd.DataFrame({"date": days, "store_nbr": 1, "family": family, "sales": daily}))
    return pd.concat(rows, ignore_index=True)


def table():
    data = sales(
        BIG=[800] * 20,
        MIDDLE=[150] * 20,
        SMALL=[80, 0] * 10,
        RARE=[0] * 15 + [0, 0, 0, 0, 100],
        NEVER=[0] * 20,
        NEW=[0] * 17 + [10, 10, 10],
    )
    return segment_series(weekly_units(data, END, weeks=20))


def test_abc_follows_the_share_of_units():
    result = table().loc[1]

    # BIG is 80.3% and MIDDLE 15% of units: a series that crosses a boundary stays in the higher group.
    assert result.loc["BIG", "abc"] == "A"
    assert result.loc["MIDDLE", "abc"] == "B"
    assert result.loc[["SMALL", "RARE", "NEVER", "NEW"], "abc"].tolist() == ["C", "C", "C", "C"]


def test_xyz_follows_how_much_weekly_sales_vary():
    result = table().loc[1]

    assert result.loc["BIG", "cv"] == pytest.approx(0.0)
    assert result.loc["SMALL", "cv"] == pytest.approx(1.0)
    assert result.loc[["BIG", "SMALL", "RARE"], "xyz"].tolist() == ["X", "Y", "Z"]


def test_series_with_no_or_too_little_history_are_z():
    result = table().loc[1]

    assert result.loc["NEVER", "xyz"] == "Z"
    assert result.loc["NEW", "xyz"] == "Z"  # only 3 weeks since its first sale


def test_every_series_has_one_segment_and_shares_add_to_one():
    result = table()

    assert len(result) == 6
    assert (result["segment"] == result["abc"] + result["xyz"]).all()
    summary = shares(result)
    assert summary["series"].sum() == 6
    assert summary["series_share"].sum() == pytest.approx(1.0)
    assert summary["units_share"].sum() == pytest.approx(1.0)


def test_weekly_units_ignore_everything_from_the_end_date_on():
    data = sales(BIG=[70] * 20)
    later = data.assign(date=data["date"] + pd.Timedelta(weeks=20), sales=999.0)

    weekly = weekly_units(pd.concat([data, later]), END, weeks=20)

    assert weekly.shape == (20, 1)
    assert weekly.to_numpy() == pytest.approx(70)


def test_accuracy_per_segment():
    rows = pd.DataFrame(
        {
            "store_nbr": 1,
            "family": ["BIG", "BIG", "NEVER"],
            "sales": [10.0, 10.0, 0.0],
            "p50": [12.0, 6.0, 0.0],
            "p10": [0.0, 0.0, 0.0],
            "p90": [11.0, 11.0, 0.0],
        }
    )

    result = accuracy_by(rows, table(), "abc")

    assert result.loc["A", "wape"] == pytest.approx(6 / 20)
    assert result.loc["A", "bias"] == pytest.approx(-2 / 20)
    assert result.loc["A", "coverage"] == 1.0
    assert np.isnan(result.loc["C", "wape"])  # nothing sold, so no percentage error
