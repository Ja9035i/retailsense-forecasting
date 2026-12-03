"""Leak-proof feature table: what we would really know 16 days before each date.

Run:  python -m retailsense.features.build
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from retailsense.data.validate import KEYS, effective_holidays, oil_daily

HORIZON = 16  # we forecast 16 days ahead, so sales features must be at least this old
LAGS = (16, 21, 28, 35)
WINDOWS = (7, 28)
WARMUP_DAYS = HORIZON + max(WINDOWS) - 1  # first day with a full history window
EARTHQUAKE = ("2016-04-16", "2016-05-16")

FEATURES = [
    "store_nbr", "family", "city", "state", "type", "cluster",
    *[f"lag_{k}" for k in LAGS],
    *[f"mean_{w}" for w in WINDOWS],
    "std_28",
    "onpromotion", "promo_share_28",
    "day_of_week", "day_of_month", "month", "year",
    "is_payday", "is_day_after_payday", "is_new_year", "is_year_end_eve", "is_earthquake",
    "national_holiday", "regional_holiday", "local_holiday", "work_day", "event",
    "oil_price",
]


def build_features(
    sales: pd.DataFrame, stores: pd.DataFrame, holidays: pd.DataFrame, oil: pd.DataFrame
) -> pd.DataFrame:
    """One row per input row (after the warm-up). Rows with blank sales are future days.

    Sales are laid out as a calendar-by-series grid, so a lag always means "that many days
    earlier" (even across missing days) and one series can never read another's values.
    """
    sales = sales.reset_index(drop=True)
    start, end = sales["date"].min(), sales["date"].max()
    calendar = pd.date_range(start, end)
    series = sales.groupby(KEYS, observed=True, sort=True).ngroup().to_numpy()
    day = (sales["date"] - start).dt.days.to_numpy()
    series_store = sales["store_nbr"].groupby(series).first().to_numpy()

    def grid(values) -> pd.DataFrame:
        table = np.full((len(calendar), len(series_store)), np.nan)
        table[day, series] = values
        return pd.DataFrame(table, index=calendar)

    def cells(table: pd.DataFrame) -> np.ndarray:
        return table.to_numpy()[day, series].astype("float32")

    sold = grid(sales["sales"].to_numpy())
    # Both masks use only that day and earlier ones.
    launched = (sold > 0).cummax()
    store_total = sold.T.groupby(series_store).sum(min_count=1).T
    closed = pd.DataFrame(store_total[series_store].to_numpy() == 0, index=calendar)
    usable = sold.where(launched & ~closed)  # blank = not a real observation of demand

    out = sales[["date", *KEYS, "sales"]].copy()
    out["trainable"] = usable.to_numpy()[day, series] >= 0

    for k in LAGS:
        out[f"lag_{k}"] = cells(usable.shift(k))
    known = usable.shift(HORIZON)
    for w in WINDOWS:
        out[f"mean_{w}"] = cells(known.rolling(w, min_periods=1).mean())
    out["std_28"] = cells(known.rolling(28, min_periods=2).std())

    # The promotion calendar is planned in advance, so it may be used up to the day itself.
    out["onpromotion"] = sales["onpromotion"]
    promo = grid(sales["onpromotion"].to_numpy())
    on_promo = (promo > 0).astype(float).where(promo.notna())
    out["promo_share_28"] = cells(on_promo.shift(1).rolling(28, min_periods=1).mean())

    out["oil_price"] = oil_daily(oil, start, end).shift(HORIZON).to_numpy()[day].astype("float32")

    _add_calendar(out)
    out = out.merge(stores, on="store_nbr", how="left", validate="many_to_one")
    _add_holidays(out, effective_holidays(holidays))

    out = out[out["date"] >= start + pd.Timedelta(days=WARMUP_DAYS)]
    return out[["date", "sales", "trainable", *FEATURES]].reset_index(drop=True)


def _add_calendar(out: pd.DataFrame) -> None:
    date = out["date"].dt
    out["day_of_week"] = date.day_of_week.astype("int8")
    out["day_of_month"] = date.day.astype("int8")
    out["month"] = date.month.astype("int8")
    out["year"] = date.year.astype("int16")
    flags = {
        "is_payday": (date.day == 15) | date.is_month_end,
        "is_day_after_payday": date.day.isin([1, 16]),
        "is_new_year": (date.month == 1) & (date.day == 1),
        "is_year_end_eve": (date.month == 12) & date.day.isin([24, 31]),
        "is_earthquake": out["date"].between(*EARTHQUAKE),
    }
    for name, flag in flags.items():
        out[name] = flag.astype("int8")


def _add_holidays(out: pd.DataFrame, holidays: pd.DataFrame) -> None:
    national = holidays["locale"] == "National"
    day_off = holidays["is_day_off"]
    # Earthquake "events" were not known in advance; is_earthquake covers that period.
    planned_event = (holidays["type"] == "Event") & ~holidays["description"].str.contains("Terremoto")

    out["national_holiday"] = out["date"].isin(holidays.loc[national & day_off, "date"]).astype("int8")
    out["work_day"] = out["date"].isin(holidays.loc[holidays["type"] == "Work Day", "date"]).astype("int8")
    out["event"] = out["date"].isin(holidays.loc[planned_event, "date"]).astype("int8")

    places_by_flag = [("regional_holiday", "Regional", "state"), ("local_holiday", "Local", "city")]
    for name, locale, column in places_by_flag:
        chosen = holidays[(holidays["locale"] == locale) & day_off]
        places = pd.MultiIndex.from_arrays([chosen["date"], chosen["locale_name"].astype(str)])
        here = pd.MultiIndex.from_arrays([out["date"], out[column].astype(str)])
        out[name] = here.isin(places).astype("int8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    folder = parser.parse_args().data_dir

    def load(name):
        return pd.read_parquet(folder / f"{name}.parquet")

    started = time.perf_counter()
    # The test period has no sales: it becomes the future rows to forecast.
    sales = pd.concat([load("train"), load("test")], ignore_index=True).drop(columns="id")
    sales["family"] = sales["family"].astype(str).astype("category")

    features = build_features(sales, load("stores"), load("holidays_events"), load("oil"))
    features.to_parquet(folder / "features.parquet", index=False)

    print(f"rows            {len(features):>10,}")
    print(f"future rows     {features['sales'].isna().sum():>10,}")
    print(f"trainable rows  {features['trainable'].sum():>10,}")
    print(f"features        {len(FEATURES):>10}")
    print(f"memory (MB)     {features.memory_usage(deep=True).sum() / 1e6:>10,.0f}")
    print(f"seconds         {time.perf_counter() - started:>10,.1f}")


if __name__ == "__main__":
    main()
