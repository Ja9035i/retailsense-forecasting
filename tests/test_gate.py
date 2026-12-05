"""The data gate: broken data must stop the pipeline. Plus the made-up bundle CI uses for Docker."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from retailsense.serving.api import create_app

ROOT = Path(__file__).resolve().parents[1]
TEST_DAYS = pd.date_range("2017-01-03", periods=16).strftime("%Y-%m-%d")

GOOD = {
    "train": "id,date,store_nbr,family,sales,onpromotion\n0,2017-01-01,1,A,5.0,0\n1,2017-01-02,1,A,0.0,1\n",
    "test": "id,date,store_nbr,family,onpromotion\n"
    + "".join(f"{i + 2},{day},1,A,0\n" for i, day in enumerate(TEST_DAYS)),
    "stores": "store_nbr,city,state,type,cluster\n1,Quito,Pichincha,D,13\n",
    "oil": "date,dcoilwtico\n2017-01-01,\n2017-01-02,52.1\n",
    "holidays_events": "date,type,locale,locale_name,description,transferred\n"
    "2017-01-01,Holiday,National,Ecuador,New Year,False\n",
}


def run_prepare(folder, **changes):
    """Run the pipeline's first step exactly as `dvc repro` does, on made-up files."""
    raw = folder / "raw"
    raw.mkdir()
    for name, text in {**GOOD, **changes}.items():
        (raw / f"{name}.csv").write_text(text, encoding="utf-8")
    command = [sys.executable, "-m", "retailsense.data.prepare"]
    command += ["--raw-dir", str(raw), "--out-dir", str(folder / "out")]
    return subprocess.run(command, capture_output=True, text=True)


def test_good_data_passes(tmp_path):
    result = run_prepare(tmp_path)

    assert result.returncode == 0, result.stderr
    assert "data checks passed" in result.stdout


@pytest.mark.parametrize(
    "table, old, new, message",
    [
        ("train", "family,sales", "family,units", "expected columns"),  # broken schema
        ("train", "A,5.0", "A,-5.0", "negative"),
        ("train", "A,5.0", "A,", "missing values"),
        ("train", "2017-01-02,1", "2017-01-01,1", "duplicate"),
        ("train", "1,2017-01-02,1,A", "1,2017-01-02,2,A", "stores not in stores"),
        ("test", f"{TEST_DAYS[3]},1,A", f"{TEST_DAYS[2]},1,A", "duplicate"),
        ("test", f"17,{TEST_DAYS[-1]},1,A,0\n", "", "16 days after"),
        ("test", f"{TEST_DAYS[0]},1,A,0", f"{TEST_DAYS[0]},1,A,-1", "negative"),
        ("stores", "D,13\n", "D,13\n1,Quito,Pichincha,D,13\n", "duplicate store"),
        ("oil", "2017-01-02,52.1", "2017-01-01,52.1", "duplicate oil"),
    ],
)
def test_broken_data_stops_the_pipeline(tmp_path, table, old, new, message):
    assert old in GOOD[table]

    result = run_prepare(tmp_path, **{table: GOOD[table].replace(old, new)})

    assert result.returncode != 0
    assert message in result.stderr


def test_the_ci_bundle_serves_and_never_overwrites_a_real_one(tmp_path):
    command = [sys.executable, str(ROOT / "scripts" / "make_smoke_bundle.py"), str(tmp_path / "bundle")]

    first = subprocess.run(command, capture_output=True, text=True)
    second = subprocess.run(command, capture_output=True, text=True)

    assert first.returncode == 0, first.stderr
    client = TestClient(create_app(tmp_path / "bundle"))
    response = client.get("/forecast", params={"store": 1, "family": "BEVERAGES"})
    assert response.status_code == 200
    assert len(response.json()["days"]) == 16
    assert second.returncode != 0 and "already" in second.stderr
