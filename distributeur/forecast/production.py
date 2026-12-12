"""Forecasts served to the agents: total units over the next h days, with a calibrated interval.

The method is the one the protocol selected on the validation folds: the 28-day moving
average (ARIMA_PLUS did not beat it on validation, see evals/forecast/NOTES.md).

The agent is asked for a total ("how many units next week?"), so the interval is built for
the total over h days, not day by day (summing daily bounds would be far too wide). For each
series and each h from 1 to 28, the method is replayed at every day of the last 168 days of
history; the quantiles of the errors on the h-day total give the interval. The interval level
is calibrated on the validation folds so that about 90% of real totals fall inside it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .baselines import MA_WINDOW
from .protocol import MAX_HORIZON, DemandMatrix

TARGET_COVERAGE = 0.90
LEVEL_GRID = (0.90, 0.92, 0.94, 0.96, 0.98, 0.99)
ERROR_DAYS = 168  # pseudo-origins used for the errors: every day of the last 24 weeks


def moving_average_totals(history: np.ndarray) -> np.ndarray:
    """Point forecast of the total over h days, h = 1..28: shape (n_series, 28)."""
    mean = history[:, -MA_WINDOW:].mean(axis=1, keepdims=True)
    return mean * np.arange(1, MAX_HORIZON + 1)


def total_errors(history: np.ndarray, error_days: int = ERROR_DAYS) -> np.ndarray:
    """Errors (actual total - forecast total), shape (n_series, n_origins, 28).

    Origin t uses days up to t and is compared with days t+1..t+h, all inside the history.
    """
    n_series, n_days = history.shape
    cum = np.concatenate([np.zeros((n_series, 1)), history.cumsum(axis=1)], axis=1)
    last = n_days - 1 - MAX_HORIZON  # latest origin whose 28 following days are known
    origins = np.arange(max(MA_WINDOW, last - error_days + 1), last + 1)
    h = np.arange(1, MAX_HORIZON + 1)
    # cum[:, k] = sum of days 0..k-1; origin t (a day index) covers days t+1..t+h.
    actual = cum[:, origins[:, None] + 1 + h] - cum[:, origins[:, None] + 1]
    mean = (cum[:, origins + 1] - cum[:, origins + 1 - MA_WINDOW]) / MA_WINDOW
    return actual - mean[:, :, None] * h


def totals_with_interval(
    history: np.ndarray, level: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(point, lower, upper) totals for h = 1..28, each of shape (n_series, 28)."""
    point = moving_average_totals(history)
    errors = total_errors(history)
    tail = (1 - level) / 2
    low = np.quantile(errors, tail, axis=1)
    high = np.quantile(errors, 1 - tail, axis=1)
    lower = np.clip(np.minimum(point + low, point), 0, None)
    upper = np.maximum(point + high, point)
    return point, lower, upper


def actual_totals(actual_days: np.ndarray) -> np.ndarray:
    """Real totals over h days, h = 1..28, from the 28 scored days."""
    return actual_days.cumsum(axis=1)


def coverage_of_totals(actual, lower, upper, horizons=(7, 28)) -> dict[int, float]:
    return {
        h: float(
            (
                (actual[:, h - 1] >= lower[:, h - 1])
                & (actual[:, h - 1] <= upper[:, h - 1])
            ).mean()
        )
        for h in horizons
    }


def calibrate_level(
    folds_data, grid=LEVEL_GRID, target=TARGET_COVERAGE
) -> tuple[float, dict]:
    """Smallest level whose mean coverage (7 and 28 days, validation folds) reaches the target.

    folds_data: list of (history, actual_days) for the validation folds.
    """
    table = {}
    for level in grid:
        covs = []
        for history, actual_days in folds_data:
            _, lower, upper = totals_with_interval(history, level)
            covs.extend(
                coverage_of_totals(actual_totals(actual_days), lower, upper).values()
            )
        table[level] = float(np.mean(covs))
    chosen = next((lv for lv in grid if table[lv] >= target), grid[-1])
    return chosen, table


def with_warehouses(matrix: DemandMatrix, store_to_wh: dict[str, str]):
    """Stack store series and warehouse series (sum of the stores each warehouse serves)."""
    stores = matrix.series.assign(
        location_id=matrix.series["store_id"], location_type="store"
    )
    wh = stores["store_id"].map(store_to_wh)
    keys = pd.DataFrame({"item_id": stores["item_id"], "location_id": wh})
    grouped = keys.groupby(["item_id", "location_id"], sort=True).indices
    wh_series = pd.DataFrame(
        [
            {"item_id": i, "location_id": w, "location_type": "warehouse"}
            for i, w in grouped
        ]
    )
    wh_units = np.stack([matrix.units[idx].sum(axis=0) for idx in grouped.values()])
    series = pd.concat(
        [stores[["item_id", "location_id", "location_type"]], wh_series],
        ignore_index=True,
    )
    return series, np.vstack([matrix.units, wh_units])
