"""Order-up-to levels: how much stock to aim for at the end of each day.

Every function returns an array of shape (days + 1, series): row 0 is set the evening before the
first day, row t + 1 at the end of day t. `cover` is the number of days the level must last
(lead time + the one-day review period).
"""

import numpy as np


def _days_ahead(window: np.ndarray, offset: int, cover: int) -> np.ndarray:
    """Rows `offset` .. `offset + cover - 1` of one window's forecast.

    A day beyond the window has no forecast yet, so the same weekday a week earlier is reused.
    """
    rows = []
    for day in range(offset, offset + cover):
        while day >= len(window):
            day -= 7
        rows.append(day)
    return window[rows]


def smart_targets(p50: list, p90: list, cover: int, k: float) -> np.ndarray:
    """Middle forecast over the covered days, plus safety stock from the P90-P50 gap.

    `p50` and `p90` hold one (window length, series) array per consecutive window. A window's
    forecast is used from the evening before it starts, never earlier. Daily gaps are combined
    as a root sum of squares, which assumes daily errors are independent.
    """
    length = len(p50[0])
    targets = []
    for row in range(length * len(p50) + 1):
        window = min(row // length, len(p50) - 1)
        offset = row - window * length
        middle = _days_ahead(p50[window], offset, cover)
        gap = np.maximum(_days_ahead(p90[window], offset, cover) - middle, 0.0)
        targets.append(middle.sum(axis=0) + k * np.sqrt((gap**2).sum(axis=0)))
    return np.array(targets)


def naive_targets(history: np.ndarray, first: int, days: int, cover: float, lookback: int) -> np.ndarray:
    """The simple rule: recent average daily sales times the number of days to keep.

    `history` is (all days, series) and `first` the row of the first simulated day.
    """
    return np.array(
        [history[first + row - lookback : first + row].mean(axis=0) * cover for row in range(days + 1)]
    )
