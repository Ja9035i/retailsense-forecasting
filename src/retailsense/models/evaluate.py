"""Rolling-origin evaluation: every model is scored the same way on the same 16-day windows.

A model is any function  model(history, future) -> one forecast per row of `future`.
`history` holds sales before the window; `future` holds the window's rows without sales.
"""

import numpy as np
import pandas as pd

from retailsense.data.validate import KEYS, series_status
from retailsense.features.build import HORIZON

LAST_DAY = pd.Timestamp("2017-08-15")  # last day with known sales
# Three back-to-back windows; the newest ends on LAST_DAY.
WINDOW_STARTS = [LAST_DAY - pd.Timedelta(days=HORIZON * k - 1) for k in (3, 2, 1)]


def _checked(actual, predicted) -> tuple[np.ndarray, np.ndarray]:
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError(f"expected {actual.size} predictions, got {predicted.size}")
    if not np.isfinite(predicted).all() or (predicted < 0).any():
        raise ValueError("predictions must be finite and not negative")
    return actual, predicted


def rmsle(actual, predicted) -> float:
    """Typical error on a log scale: being 2x out costs about the same for small and big sellers."""
    actual, predicted = _checked(actual, predicted)
    return float(np.sqrt(np.mean((np.log1p(predicted) - np.log1p(actual)) ** 2)))


def mae(actual, predicted) -> float:
    """Average miss in units."""
    actual, predicted = _checked(actual, predicted)
    return float(np.mean(np.abs(actual - predicted)))


def wape(actual, predicted) -> float:
    """Total miss as a share of total sales."""
    actual, predicted = _checked(actual, predicted)
    total = actual.sum()
    return float(np.abs(actual - predicted).sum() / total) if total else float("nan")


def split_window(sales: pd.DataFrame, start) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """(history before `start`, window rows without sales, the window's real sales)."""
    start = pd.Timestamp(start)
    end = start + pd.Timedelta(days=HORIZON - 1)
    if sales["date"].max() < end:
        raise ValueError(f"the window starting {start.date()} does not have a full {HORIZON} days")
    history = sales[sales["date"] < start]
    window = sales[sales["date"].between(start, end)]
    return history, window.drop(columns="sales"), window["sales"].to_numpy()


def evaluate(model, sales: pd.DataFrame, window_starts=WINDOW_STARTS) -> pd.DataFrame:
    """Scores per window: overall (ALL), without dead series (ALL_LIVE) and per family."""
    rows = []
    for start in window_starts:
        history, future, actual = split_window(sales, start)
        predicted = np.asarray(model(history, future.copy()), dtype=float)
        _checked(actual, predicted)

        status = series_status(history, as_of=pd.Timestamp(start) - pd.Timedelta(days=1))
        status = future[KEYS].merge(status[[*KEYS, "status"]], on=KEYS, how="left")["status"]
        family = future["family"].astype(str).to_numpy()
        groups = {"ALL": np.ones(len(future), dtype=bool), "ALL_LIVE": (status == "active").to_numpy()}
        groups |= {name: family == name for name in sorted(set(family))}

        for name, chosen in groups.items():
            if not chosen.any():
                continue
            a, p = actual[chosen], predicted[chosen]
            rows.append((pd.Timestamp(start), name, int(chosen.sum()), rmsle(a, p), mae(a, p), wape(a, p)))
    return pd.DataFrame(rows, columns=["window", "family", "rows", "rmsle", "mae", "wape"])
