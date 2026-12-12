"""Forecasts served to the agents: total units over the next h days, with a calibrated interval.

The method is the one the protocol selected on the validation folds: the global LightGBM
model (distributeur/forecast/gbm.py), which beat the 28-day moving average and ARIMA_PLUS
there (see evals/forecast/NOTES.md). The moving average functions stay for comparison.

The agent is asked for a total ("how many units next week?"), so the interval is built for
the total over h days, not day by day (summing daily bounds would be far too wide). For each
series and each h from 1 to 28, the method is replayed at pseudo-origins over the last 168
days of history; the quantiles of the errors on the h-day total give the interval. For
LightGBM these days are inside its training window, so the errors are optimistic: the
interval level is calibrated on the validation folds so that about 90% of real totals fall
inside it, which corrects for that.

Warehouse series are the summed demand of the stores each warehouse serves: their forecast
is the sum of the store forecasts, with their own errors and interval.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .baselines import MA_WINDOW
from .protocol import MAX_HORIZON, DemandMatrix

TARGET_COVERAGE = 0.90
LEVEL_GRID = (0.90, 0.92, 0.94, 0.96, 0.98, 0.99)
ERROR_DAYS = 168  # pseudo-origins used for the errors: every day of the last 24 weeks
GBM_ERROR_STEP = (
    2  # LightGBM: every other day of those 24 weeks (84 replays of the model)
)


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


def interval(
    point: np.ndarray, errors: np.ndarray, level: float
) -> tuple[np.ndarray, np.ndarray]:
    """Bounds = point + quantiles of the total errors (n_series, n_origins, 28) per series."""
    tail = (1 - level) / 2
    low = np.quantile(errors, tail, axis=1)
    high = np.quantile(errors, 1 - tail, axis=1)
    lower = np.clip(np.minimum(point + low, point), 0, None)
    upper = np.maximum(point + high, point)
    return lower, upper


def totals_with_interval(
    history: np.ndarray, level: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Moving average: (point, lower, upper) totals for h = 1..28, each (n_series, 28)."""
    point = moving_average_totals(history)
    return (point, *interval(point, total_errors(history), level))


def gbm_totals(inputs, origin: int, groups, model=None):
    """LightGBM totals for store and warehouse series, as of day index `origin`.

    Returns (point (n_all, 28), errors (n_all, n_origins, 28), model). The model is trained
    on the history up to the origin unless one is given.
    """
    from . import gbm

    if model is None:
        model = gbm.fit(*gbm.training_set(inputs, origin))
    last = origin - MAX_HORIZON
    pseudo = [last - GBM_ERROR_STEP * k for k in range(ERROR_DAYS // GBM_ERROR_STEP)]
    daily = stack_warehouses(gbm.predict_days(model, inputs, [origin, *pseudo]), groups)
    units = stack_warehouses(inputs.matrix.units[:, : origin + 1], groups)
    cum = np.concatenate([np.zeros((len(units), 1)), units.cumsum(axis=1)], axis=1)
    p = np.array(pseudo)
    h = np.arange(1, MAX_HORIZON + 1)
    actual = cum[:, p[:, None] + 1 + h] - cum[:, p[:, None] + 1]
    totals = daily.cumsum(axis=2)
    return totals[:, 0], actual - totals[:, 1:], model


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


def calibrate_from_errors(
    folds_data, grid=LEVEL_GRID, target=TARGET_COVERAGE
) -> tuple[float, dict]:
    """Same as calibrate_level, from precomputed (point, errors, actual_days) per fold."""
    table = {}
    for level in grid:
        covs = []
        for point, errors, actual_days in folds_data:
            lower, upper = interval(point, errors, level)
            covs.extend(
                coverage_of_totals(actual_totals(actual_days), lower, upper).values()
            )
        table[level] = float(np.mean(covs))
    chosen = next((lv for lv in grid if table[lv] >= target), grid[-1])
    return chosen, table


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


def warehouse_groups(matrix: DemandMatrix, store_to_wh: dict[str, str]):
    """(series of stores then warehouses, store row indices of each warehouse series)."""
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
    series = pd.concat(
        [stores[["item_id", "location_id", "location_type"]], wh_series],
        ignore_index=True,
    )
    return series, list(grouped.values())


def stack_warehouses(store_rows: np.ndarray, groups) -> np.ndarray:
    """Store rows, then one summed row per warehouse series (along the first axis)."""
    wh = np.stack([store_rows[idx].sum(axis=0) for idx in groups])
    return np.concatenate([store_rows, wh])


def with_warehouses(matrix: DemandMatrix, store_to_wh: dict[str, str]):
    """Stack store series and warehouse series (sum of the stores each warehouse serves)."""
    series, groups = warehouse_groups(matrix, store_to_wh)
    return series, stack_warehouses(matrix.units, groups)
