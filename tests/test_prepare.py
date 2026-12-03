"""Tests for the CSV -> Parquet step, on tiny made-up files (never the real 122 MB one)."""

import pandas as pd
import pytest

from retailsense.data.prepare import prepare

SAMPLES = {
    "train": (
        "id,date,store_nbr,family,sales,onpromotion\n"
        "0,2013-01-01,1,AUTOMOTIVE,0.0,0\n"
        "1,2013-01-01,54,BABY CARE,2.511,741\n"
        "2,2013-01-02,1,AUTOMOTIVE,124717.0,3\n"
    ),
    "test": "id,date,store_nbr,family,onpromotion\n3,2017-08-16,1,AUTOMOTIVE,0\n",
    "stores": "store_nbr,city,state,type,cluster\n1,Quito,Pichincha,D,13\n",
    "oil": "date,dcoilwtico\n2013-01-01,\n2013-01-02,93.14\n",
    "holidays_events": (
        "date,type,locale,locale_name,description,transferred\n"
        "2012-03-02,Holiday,Local,Manta,Fundacion de Manta,False\n"
        "2012-10-09,Holiday,National,Ecuador,Independencia de Guayaquil,True\n"
    ),
}


def write_samples(folder, **overrides):
    folder.mkdir()
    for name, text in {**SAMPLES, **overrides}.items():
        (folder / f"{name}.csv").write_text(text, encoding="utf-8")
    return folder


@pytest.fixture
def raw_dir(tmp_path):
    return write_samples(tmp_path / "raw")


def test_writes_one_parquet_per_csv_with_the_same_row_count(raw_dir, tmp_path):
    out = tmp_path / "processed"

    counts = prepare(raw_dir, out)

    assert counts == {"train": 3, "test": 1, "stores": 1, "oil": 2, "holidays_events": 2}
    for name, rows in counts.items():
        assert len(pd.read_parquet(out / f"{name}.parquet")) == rows


def test_column_types_survive_the_round_trip(raw_dir, tmp_path):
    prepare(raw_dir, tmp_path / "out")

    train = pd.read_parquet(tmp_path / "out" / "train.parquet")

    assert pd.api.types.is_datetime64_any_dtype(train["date"])
    assert train["store_nbr"].dtype == "int8"
    assert train["onpromotion"].dtype == "int16"
    assert train["sales"].dtype == "float64"
    assert isinstance(train["family"].dtype, pd.CategoricalDtype)


def test_values_are_not_changed(raw_dir, tmp_path):
    prepare(raw_dir, tmp_path / "out")

    train = pd.read_parquet(tmp_path / "out" / "train.parquet")
    oil = pd.read_parquet(tmp_path / "out" / "oil.parquet")
    holidays = pd.read_parquet(tmp_path / "out" / "holidays_events.parquet")

    assert train["sales"].tolist() == [0.0, 2.511, 124717.0]
    assert train["onpromotion"].tolist() == [0, 741, 3]
    assert pd.isna(oil["dcoilwtico"][0]) and oil["dcoilwtico"][1] == 93.14
    assert holidays["transferred"].tolist() == [False, True]


def test_missing_file_is_named_in_the_error(raw_dir, tmp_path):
    (raw_dir / "oil.csv").unlink()

    with pytest.raises(FileNotFoundError, match="oil.csv"):
        prepare(raw_dir, tmp_path / "out")


def test_unexpected_columns_are_rejected(tmp_path):
    raw = write_samples(tmp_path / "raw", stores="store_nbr,city\n1,Quito\n")

    with pytest.raises(ValueError, match="stores.csv"):
        prepare(raw, tmp_path / "out")


def test_number_too_big_for_its_type_is_rejected_not_wrapped(tmp_path):
    # 200 does not fit in int8 (max 127); a silent cast would turn it into -56.
    bad = "store_nbr,city,state,type,cluster\n200,Quito,Pichincha,D,13\n"
    raw = write_samples(tmp_path / "raw", stores=bad)

    with pytest.raises(ValueError, match="store_nbr"):
        prepare(raw, tmp_path / "out")
