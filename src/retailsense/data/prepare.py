"""Convert the five raw Favorita CSV files to typed Parquet files.

Run:  python -m retailsense.data.prepare
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from retailsense.data.gate import check_data

# Column -> type for every file. "date" columns are parsed as YYYY-MM-DD.
SCHEMAS = {
    "train": {
        "id": "int32",
        "date": "date",
        "store_nbr": "int8",
        "family": "category",
        "sales": "float64",
        "onpromotion": "int16",
    },
    "test": {
        "id": "int32",
        "date": "date",
        "store_nbr": "int8",
        "family": "category",
        "onpromotion": "int16",
    },
    "stores": {
        "store_nbr": "int8",
        "city": "category",
        "state": "category",
        "type": "category",
        "cluster": "int8",
    },
    "oil": {"date": "date", "dcoilwtico": "float64"},
    "holidays_events": {
        "date": "date",
        "type": "category",
        "locale": "category",
        "locale_name": "category",
        "description": "string",
        "transferred": "bool",
    },
}


def read_typed_csv(path: Path, schema: dict[str, str]) -> pd.DataFrame:
    """Read one CSV and apply its schema, failing loudly instead of changing values."""
    frame = pd.read_csv(path)
    if list(frame.columns) != list(schema):
        raise ValueError(f"{path.name}: expected columns {list(schema)}, found {list(frame.columns)}")

    for column, kind in schema.items():
        if kind == "date":
            frame[column] = pd.to_datetime(frame[column], format="%Y-%m-%d")
            continue
        if kind.startswith("int"):
            # Casting alone would silently wrap a too-large number around.
            limits = np.iinfo(kind)
            if not frame[column].between(limits.min, limits.max).all():
                raise ValueError(f"{path.name}: {column} has missing or out-of-range values for {kind}")
        if kind == "bool" and frame[column].dtype != bool:
            raise ValueError(f"{path.name}: column {column} must contain only True/False")
        frame[column] = frame[column].astype(kind)
    return frame


def prepare(raw_dir: Path, out_dir: Path) -> dict[str, int]:
    """Write one Parquet file per CSV and return the row count of each."""
    missing = [f"{name}.csv" for name in SCHEMAS if not (raw_dir / f"{name}.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing in {raw_dir}: {', '.join(missing)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, schema in SCHEMAS.items():
        frame = read_typed_csv(raw_dir / f"{name}.csv", schema)
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)
        counts[name] = len(frame)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    for name, rows in prepare(args.raw_dir, args.out_dir).items():
        print(f"{name:<16}{rows:>10,} rows")

    # The gate: if this raises, the pipeline step fails and nothing later runs on bad data.
    check_data(args.out_dir)
    print("data checks passed")


if __name__ == "__main__":
    main()
