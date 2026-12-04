"""The gate: checks the prepared tables and stops the pipeline if any of them is broken.

Runs at the end of `python -m retailsense.data.prepare`. Column names and types are already
checked there, while reading the CSV files; this checks what is inside them.
"""

from pathlib import Path

import pandas as pd

from retailsense.data.validate import KEYS, check_integrity
from retailsense.features.build import HORIZON

TABLES = ["train", "test", "stores", "oil", "holidays_events"]


def check_data(folder: Path) -> dict[str, int]:
    """Raise ValueError naming the first problem. Returns the row count of each table."""
    tables = {name: pd.read_parquet(Path(folder) / f"{name}.parquet") for name in TABLES}
    empty = [name for name, table in tables.items() if table.empty]
    if empty:
        raise ValueError(f"empty tables: {empty}")
    train, test, stores = tables["train"], tables["test"], tables["stores"]

    check_integrity(train)

    if test[["date", *KEYS, "onpromotion"]].isna().any().any():
        raise ValueError("test: missing values")
    if test.duplicated(["date", *KEYS]).any():
        raise ValueError("test: duplicate date-store-family rows")
    if (test["onpromotion"] < 0).any():
        raise ValueError("test: negative promotion counts")
    expected = pd.date_range(train["date"].max() + pd.Timedelta(days=1), periods=HORIZON)
    if not pd.DatetimeIndex(test["date"].unique()).sort_values().equals(expected):
        raise ValueError(f"test: dates must be exactly the {HORIZON} days after the last training day")

    if stores["store_nbr"].duplicated().any():
        raise ValueError("stores: duplicate store rows")
    unknown = sorted((set(train["store_nbr"]) | set(test["store_nbr"])) - set(stores["store_nbr"]))
    if unknown:
        raise ValueError(f"stores not in stores.csv: {[int(s) for s in unknown]}")

    if tables["oil"]["date"].duplicated().any():
        raise ValueError("oil: duplicate oil price dates")

    return {name: len(table) for name, table in tables.items()}
