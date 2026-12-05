"""A tiny made-up serving bundle, so CI can build and start the container without the real data.

Run:  python scripts/make_smoke_bundle.py models/serving
"""

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from retailsense.features.build import FEATURES
from retailsense.models.train import CATEGORICAL
from retailsense.serving.bundle import MODELS, save_bundle


def main(out: Path) -> None:
    if (out / "meta.json").exists():
        sys.exit(f"{out} already holds a bundle; not overwriting it with a made-up one")

    dates = pd.date_range("2017-01-01", periods=116)
    last_sale_day = dates[99]  # the 16 days after it are forecast
    features = pd.MultiIndex.from_product(
        [dates, [1], ["BEVERAGES"]], names=["date", "store_nbr", "family"]
    ).to_frame(index=False)
    for name in FEATURES:
        if name not in features:
            features[name] = 0.0
    features["city"] = features["state"] = features["type"] = "x"
    features["cluster"] = 1
    features["day_of_week"] = features["date"].dt.day_of_week
    features["sales"] = 10.0 + np.arange(len(features)) % 7

    typed = features.astype({column: "category" for column in CATEGORICAL})
    history = typed[typed["date"] <= last_sale_day]
    data = lgb.Dataset(history[FEATURES], label=np.log1p(history["sales"]))
    booster = lgb.train({"objective": "regression", "verbosity": -1, "min_data_in_leaf": 5}, data, 10)

    save_bundle(
        out,
        {name: booster for name in MODELS},
        features,
        features[features["date"] <= last_sale_day][["date", "store_nbr", "family", "sales"]],
        adjustment=0.0,
        settings={"lead_time": 2, "safety_multiplier": 1.0},
        version=0,
    )
    print(f"made-up bundle -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
