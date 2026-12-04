"""The web service: forecasts and order advice from a small bundle, with clear errors."""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from retailsense.features.build import FEATURES
from retailsense.models.train import CATEGORICAL
from retailsense.serving.api import create_app
from retailsense.serving.bundle import save_bundle

DATES = pd.date_range("2017-01-01", periods=216)
LAST_SALE_DAY = DATES[199]  # the 16 days after it are forecast
SETTINGS = {"lead_time": 2, "safety_multiplier": 1.0}


def booster(typed, target, **params):
    settings = {"objective": "regression", "verbosity": -1, "min_data_in_leaf": 5} | params
    return lgb.train(settings, lgb.Dataset(typed[FEATURES], label=target), num_boost_round=40)


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    """Two stores; LIVE sells more on promotion, DEAD never sells."""
    rng = np.random.default_rng(0)
    features = pd.MultiIndex.from_product(
        [DATES, [1, 2], ["LIVE", "DEAD"]], names=["date", "store_nbr", "family"]
    ).to_frame(index=False)
    for name in FEATURES:
        if name not in features:
            features[name] = 0.0
    features["city"] = features["state"] = features["type"] = "x"
    features["cluster"] = 1
    features["onpromotion"] = rng.integers(0, 2, len(features))
    features["day_of_week"] = features["date"].dt.day_of_week
    sales = 10 + 30 * features["onpromotion"] + rng.integers(0, 10, len(features))
    features["sales"] = np.where(features["family"] == "DEAD", 0.0, sales)
    features.loc[features["date"] > LAST_SALE_DAY, "sales"] = np.nan

    typed = features.astype({column: "category" for column in CATEGORICAL})
    train = typed[typed["date"] <= LAST_SALE_DAY]
    target = np.log1p(train["sales"])
    models = {"point": booster(train, target)}
    for name, alpha in [("p10", 0.1), ("p50", 0.5), ("p90", 0.9)]:
        models[name] = booster(train, target, objective="quantile", alpha=alpha)
    history = features[features["date"] <= LAST_SALE_DAY][["date", "store_nbr", "family", "sales"]]

    path = tmp_path_factory.mktemp("bundle")
    save_bundle(path, models, features, history, adjustment=0.05, settings=SETTINGS, version=3)
    return path


@pytest.fixture(scope="module")
def client(bundle_dir):
    return TestClient(create_app(bundle_dir))


def test_health_names_the_model_and_the_forecast_dates(client):
    body = client.get("/health").json()

    assert body == {
        "status": "ok",
        "model_version": 3,
        "first_date": "2017-07-20",
        "last_date": "2017-08-04",
        "series": 4,
    }


def test_forecast_gives_ordered_ranges_and_drivers_for_each_day(client):
    response = client.get("/forecast", params={"store": 1, "family": "LIVE", "horizon": 3})

    assert response.status_code == 200
    days = response.json()["days"]
    assert [d["date"] for d in days] == ["2017-07-20", "2017-07-21", "2017-07-22"]
    for day in days:
        assert 0 <= day["p10"] <= day["p50"] <= day["p90"]
        assert day["forecast"] > 0
        assert len(day["drivers"]) == 3
        assert "promotion" in " ".join(d["text"] for d in day["drivers"])


def test_a_dead_series_is_forecast_zero_and_says_why(client):
    body = client.get("/forecast", params={"store": 2, "family": "DEAD"}).json()

    assert len(body["days"]) == 16
    assert all(d["forecast"] == d["p10"] == d["p90"] == 0 for d in body["days"])
    assert "never sold" in body["note"]


@pytest.mark.parametrize(
    "params",
    [
        {"store": 1},
        {"store": "one", "family": "LIVE"},
        {"store": 1, "family": "LIVE", "horizon": 0},
        {"store": 1, "family": "LIVE", "horizon": 17},
    ],
)
def test_bad_forecast_input_is_rejected(client, params):
    assert client.get("/forecast", params=params).status_code == 422


@pytest.mark.parametrize("store, family", [(99, "LIVE"), (1, "NOPE")])
def test_unknown_store_or_family_is_not_found(client, store, family):
    response = client.get("/forecast", params={"store": store, "family": family})

    assert response.status_code == 404
    assert str(family if family == "NOPE" else store) in response.json()["detail"]


def test_replenish_orders_up_to_the_forecast_plus_safety_stock(client):
    days = client.get("/forecast", params={"store": 1, "family": "LIVE", "horizon": 3}).json()["days"]
    middle = sum(d["p50"] for d in days)
    safety = np.sqrt(sum((d["p90"] - d["p50"]) ** 2 for d in days))

    body = client.post(
        "/replenish", json={"store": 1, "family": "LIVE", "stock_on_hand": 10, "on_order": 5}
    ).json()

    assert body["covers_days"] == 3
    assert body["order_up_to"] == pytest.approx(middle + safety)
    assert body["safety_stock"] == pytest.approx(safety)
    assert body["order_quantity"] == pytest.approx(middle + safety - 15)
    assert "assum" in body["note"].lower()


def test_replenish_never_orders_a_negative_amount(client):
    body = client.post("/replenish", json={"store": 1, "family": "LIVE", "stock_on_hand": 1e6}).json()

    assert body["order_quantity"] == 0


@pytest.mark.parametrize(
    "extra",
    [{"stock_on_hand": -1}, {"lead_time": 16}, {"safety_multiplier": -1}, {"stok": 3}],
)
def test_bad_replenish_input_is_rejected(client, extra):
    request = {"store": 1, "family": "LIVE", "stock_on_hand": 0} | extra

    assert client.post("/replenish", json=request).status_code == 422


def test_the_web_app_address_is_allowed_to_call_the_api(client):
    response = client.get("/health", headers={"Origin": "http://localhost:5173"})

    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_the_bundle_does_not_need_the_sales_history(bundle_dir):
    names = {p.name for p in bundle_dir.iterdir()}
    rows = pd.read_parquet(bundle_dir / "rows.parquet")

    assert names == {"point.txt", "p10.txt", "p50.txt", "p90.txt", "rows.parquet", "meta.json"}
    assert rows["date"].min() > LAST_SALE_DAY
    assert "sales" not in rows
