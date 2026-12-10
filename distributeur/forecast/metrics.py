"""Forecast metrics, computed over every series and day of a horizon.

- WAPE = sum |actual - forecast| / sum actual. Robust to the many zero days of M5 (MAPE is
  not defined there) and weighted by volume, which is what stock decisions care about.
- Bias = sum (forecast - actual) / sum actual. Positive means over-forecasting.
- Coverage = share of (series, day) actuals inside the prediction interval. A 90% interval
  should cover about 90%; much less means the interval is too narrow to size safety stock.
- Width = mean interval width relative to mean actual demand, so that a method cannot buy
  coverage with huge intervals unnoticed.
"""

from __future__ import annotations

import numpy as np


def wape(actual: np.ndarray, point: np.ndarray) -> float:
    return float(np.abs(actual - point).sum() / actual.sum())


def bias(actual: np.ndarray, point: np.ndarray) -> float:
    return float((point - actual).sum() / actual.sum())


def coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(((actual >= lower) & (actual <= upper)).mean())


def relative_width(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float((upper - lower).mean() / actual.mean())


def score(
    actual: np.ndarray,
    point: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    horizon: int,
) -> dict:
    """All metrics on the first `horizon` days."""
    a, p, lo, hi = (x[:, :horizon] for x in (actual, point, lower, upper))
    return {
        "wape": wape(a, p),
        "bias": bias(a, p),
        "coverage": coverage(a, lo, hi),
        "width": relative_width(a, lo, hi),
    }
