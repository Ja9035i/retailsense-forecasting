"""The web service: forecasts with ranges and reasons, and how much to order.

Run:  uvicorn retailsense.serving.api:create_app --factory   (then open http://127.0.0.1:8000/docs)

RETAILSENSE_BUNDLE          the serving folder (default models/serving)
RETAILSENSE_ALLOWED_ORIGINS web addresses allowed to call it from a browser, comma separated
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from retailsense.decision.policy import smart_targets
from retailsense.features.build import FEATURES, HORIZON
from retailsense.models.explain import Explainer
from retailsense.models.quantile import COLUMNS, apply_adjustment, fix_crossing
from retailsense.serving.bundle import load_bundle

DRIVERS = 3


class ReplenishRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    store: int
    family: str = Field(max_length=100)
    stock_on_hand: float = Field(ge=0)
    on_order: float = Field(default=0, ge=0)
    # The order must cover lead_time + 1 days, and only HORIZON days are forecast.
    lead_time: int | None = Field(default=None, ge=0, le=HORIZON - 1)
    safety_multiplier: float | None = Field(default=None, ge=0, le=10)


class Service:
    def __init__(self, bundle_dir):
        models, rows, self.meta = load_bundle(bundle_dir)
        status = {(store, family): state for store, family, state in self.meta["status"]}
        self.explainer = Explainer.from_parts(models.pop("point"), rows, status)
        self.quantiles = models
        self.stores = {store for store, _ in status}
        self.families = {family for _, family in status}

    def _state(self, store: int, family: str) -> str:
        if store not in self.stores:
            raise HTTPException(404, f"unknown store {store}")
        if family not in self.families:
            raise HTTPException(404, f"unknown family {family!r}")
        return self.explainer.status.get((store, family), "never_sold")

    def forecast(self, store: int, family: str, horizon: int) -> dict:
        state = self._state(store, family)
        dates = pd.date_range(self.explainer.first, periods=horizon)
        points = [self.explainer.explain(store, family, date, top=DRIVERS) for date in dates]
        ranges = self._ranges(store, family, dates, state)
        days = [
            {"date": point["date"], "forecast": point["forecast"]}
            | {name: float(ranges.loc[i, name]) for name in COLUMNS}
            | {"drivers": [{"text": d["text"], "percent": d["percent"]} for d in point["drivers"]]}
            for i, point in enumerate(points)
        ]
        return {"store": store, "family": family, "status": state, "note": points[0]["note"], "days": days}

    def _ranges(self, store: int, family: str, dates, state: str) -> pd.DataFrame:
        """P10 / P50 / P90 for each date. Dead series are 0 by rule."""
        if state != "active":
            return pd.DataFrame(0.0, index=range(len(dates)), columns=COLUMNS)
        rows = self.explainer.rows
        chosen = rows[
            rows["date"].isin(dates)
            & (rows["store_nbr"].astype(int) == store)
            & (rows["family"].astype(str) == family)
        ].sort_values("date")
        raw = pd.DataFrame(
            {
                name: np.clip(np.expm1(model.predict(chosen[FEATURES])), 0.0, None)
                for name, model in self.quantiles.items()
            }
        )
        return apply_adjustment(fix_crossing(raw), self.meta["adjustment"])

    def replenish(self, request: ReplenishRequest) -> dict:
        lead = self.meta["lead_time"] if request.lead_time is None else request.lead_time
        k = request.safety_multiplier
        k = self.meta["safety_multiplier"] if k is None else k
        cover = lead + 1
        state = self._state(request.store, request.family)
        dates = pd.date_range(self.explainer.first, periods=HORIZON)
        ranges = self._ranges(request.store, request.family, dates, state)
        p50, p90 = (ranges[[name]].to_numpy(dtype=float) for name in ["p50", "p90"])
        target = float(smart_targets([p50], [p90], cover, k)[0, 0])
        return {
            "store": request.store,
            "family": request.family,
            "lead_time": lead,
            "safety_multiplier": k,
            "covers_days": cover,
            "order_up_to": target,
            "safety_stock": target - float(p50[:cover].sum()),
            "order_quantity": max(target - request.stock_on_hand - request.on_order, 0.0),
            "note": "Advice built on assumed delivery times and costs; the data holds no real stock. "
            "Units are as recorded (items or weight).",
        }


def create_app(bundle_dir: Path | None = None) -> FastAPI:
    service = Service(bundle_dir or os.environ.get("RETAILSENSE_BUNDLE", "models/serving"))
    app = FastAPI(title="RetailSense", description="Demand forecasts and order advice.")
    origins = os.environ.get("RETAILSENSE_ALLOWED_ORIGINS", "http://localhost:5173")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin.strip() for origin in origins.split(",")],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/health")
    def health() -> dict:
        meta = service.meta
        return {
            "status": "ok",
            "model_version": meta["model_version"],
            "first_date": meta["first_date"],
            "last_date": meta["last_date"],
            "series": len(meta["status"]),
        }

    @app.get("/forecast")
    def forecast(
        store: int,
        family: str = Query(max_length=100),
        horizon: int = Query(default=HORIZON, ge=1, le=HORIZON),
    ) -> dict:
        return service.forecast(store, family, horizon)

    @app.post("/replenish")
    def replenish(request: ReplenishRequest) -> dict:
        return service.replenish(request)

    return app
