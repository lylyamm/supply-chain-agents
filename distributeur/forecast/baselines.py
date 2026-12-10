"""Baselines every model must beat, with empirical prediction intervals.

- seasonal_naive: each day repeats the same weekday of the last observed week.
- moving_average: every day gets the mean of the last 28 days.

Both take the history up to the origin (series x days) and return a point forecast for the
next 28 days. Intervals come from the method's own errors: the method is backtested inside
the history (pseudo-origins every 28 days before the origin), and the 5% and 95% quantiles of
each series' errors are added to its forecast. No day after the origin is used.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .protocol import INTERVAL_LEVEL, MAX_HORIZON

Method = Callable[[np.ndarray, int], np.ndarray]

MA_WINDOW = 28
# Pseudo-origins used to measure each series' errors (6 x 28 = 168 days).
BACKTEST_WINDOWS = 6


def seasonal_naive(history: np.ndarray, horizon: int = MAX_HORIZON) -> np.ndarray:
    last_week = history[:, -7:]
    reps = -(-horizon // 7)
    return np.tile(last_week, reps)[:, :horizon]


def moving_average(history: np.ndarray, horizon: int = MAX_HORIZON) -> np.ndarray:
    mean = history[:, -MA_WINDOW:].mean(axis=1, keepdims=True)
    return np.repeat(mean, horizon, axis=1)


METHODS: dict[str, Method] = {
    "seasonal_naive": seasonal_naive,
    "moving_average": moving_average,
}


@dataclass
class Forecast:
    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def backtest_errors(
    method: Method, history: np.ndarray, windows: int = BACKTEST_WINDOWS
) -> np.ndarray:
    """Errors (actual - forecast) of the method at pseudo-origins inside the history."""
    errors = []
    n_days = history.shape[1]
    for k in range(1, windows + 1):
        cut = n_days - k * MAX_HORIZON
        if cut < MA_WINDOW:
            break
        predicted = method(history[:, :cut], MAX_HORIZON)
        errors.append(history[:, cut : cut + MAX_HORIZON] - predicted)
    if not errors:
        raise ValueError("History too short to measure the method's errors.")
    return np.concatenate(errors, axis=1)


def forecast(
    method: Method, history: np.ndarray, level: float = INTERVAL_LEVEL
) -> Forecast:
    point = method(history, MAX_HORIZON)
    errors = backtest_errors(method, history)
    tail = (1 - level) / 2
    low_q = np.quantile(errors, tail, axis=1, keepdims=True)
    high_q = np.quantile(errors, 1 - tail, axis=1, keepdims=True)
    # Demand is never negative; the interval always contains the point forecast.
    lower = np.clip(np.minimum(point + low_q, point), 0, None)
    upper = np.maximum(point + high_q, point)
    return Forecast(point=point, lower=lower, upper=upper)
