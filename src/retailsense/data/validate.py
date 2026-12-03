"""Data checks and the treatment rules decided during EDA (see reports/eda.md)."""

import pandas as pd

KEYS = ["store_nbr", "family"]
TRAIN_COLUMNS = ["date", *KEYS, "sales", "onpromotion"]
DEAD_DAYS = 90


def check_integrity(train: pd.DataFrame) -> None:
    """Raise ValueError if the sales table is broken in a way no model should accept."""
    missing = [column for column in TRAIN_COLUMNS if column not in train.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")

    blanks = int(train[TRAIN_COLUMNS].isna().sum().sum())
    if blanks:
        raise ValueError(f"missing values: {blanks}")

    duplicates = int(train.duplicated(["date", *KEYS]).sum())
    if duplicates:
        raise ValueError(f"duplicate date-store-family rows: {duplicates}")

    negative = int((train["sales"] < 0).sum() + (train["onpromotion"] < 0).sum())
    if negative:
        raise ValueError(f"negative sales or promotion counts: {negative}")


def missing_dates(dates) -> pd.DatetimeIndex:
    """Calendar days between the first and last date that do not appear at all."""
    present = pd.DatetimeIndex(pd.Series(dates).unique())
    return pd.date_range(present.min(), present.max()).difference(present)


def series_status(train: pd.DataFrame, as_of, dead_days: int = DEAD_DAYS) -> pd.DataFrame:
    """One row per series: first sale, last sale and status, using only data up to `as_of`.

    "dead" means no sale in the last `dead_days` days (their forecast is 0).
    Taking `as_of` keeps the rule honest when it is used inside a backtest.
    """
    as_of = pd.Timestamp(as_of)
    known = train[train["date"] <= as_of]
    all_series = known[KEYS].drop_duplicates()

    sold = known[known["sales"] > 0]
    sales_dates = sold.groupby(KEYS, observed=True)["date"].agg(first_sale="min", last_sale="max")
    status = all_series.merge(sales_dates.reset_index(), on=KEYS, how="left")

    status["status"] = "active"
    status.loc[status["last_sale"] <= as_of - pd.Timedelta(days=dead_days), "status"] = "dead"
    status.loc[status["last_sale"].isna(), "status"] = "never_sold"
    return status.reset_index(drop=True)


def effective_holidays(holidays: pd.DataFrame) -> pd.DataFrame:
    """Holidays as people actually experienced them.

    A row with transferred=True was an ordinary working day (the day off moved to the
    matching "Transfer" row), so it is dropped. "Work Day" and "Event" rows are kept
    as information but are not days off.
    """
    result = holidays[~holidays["transferred"]].copy()
    result["is_day_off"] = ~result["type"].isin(["Work Day", "Event"])
    return result.reset_index(drop=True)


def oil_daily(oil: pd.DataFrame, start, end) -> pd.Series:
    """Oil price for every calendar day, copying the last known price forward only."""
    prices = oil.set_index("date")["dcoilwtico"].sort_index()
    return prices.reindex(pd.date_range(start, end)).ffill()
