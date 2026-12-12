"""Refresh: retrain the model and recompute the served forecasts from the sales revealed so far.

Run by the replay on each cycle day (daily by default), as forecast-rw. It reads `live.sales`, `live.calendar` and
`live.prices` up to the given day, retrains the global LightGBM model on them (about a
minute), uses the interval level calibrated by evals/forecast/build_production.py
(`forecast.calibration`), and writes:
- `forecast.production_forecasts`: what the forecasting agent serves now (replaced);
- `forecast.forecast_history`: the 7 and 28-day forecasts issued that day (appended), so
  that monitoring can check them once the days have passed.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from . import bq, gbm
from .production import gbm_totals, interval, warehouse_groups
from .protocol import MAX_HORIZON, DemandMatrix

METHOD = "lightgbm_global"
FALLBACK_LEVEL = 0.99
CHECKED_HORIZONS = (7, 28)

LOCATIONS_SQL = f"""
SELECT location_id, warehouse_id
FROM `{bq.PROJECT}.sim.locations`
WHERE location_type = 'store'
"""
LEVEL_SQL = f"""
SELECT interval_level FROM `{bq.DATASET}.calibration`
ORDER BY built_at DESC LIMIT 1
"""


def calibrated_level(client) -> float:
    try:
        rows = list(client.query(LEVEL_SQL).result())
    except Exception:  # noqa: BLE001 - no calibration yet
        rows = []
    return float(rows[0]["interval_level"]) if rows else FALLBACK_LEVEL


def store_to_warehouse(client) -> dict[str, str]:
    return {
        r["location_id"]: r["warehouse_id"]
        for r in client.query(LOCATIONS_SQL).result()
    }


def forecast_frames(series, point, lower, upper, day: dt.date, level: float):
    """(production rows for h = 1..28, history rows for the checked horizons)."""
    n = len(series)
    h = np.tile(np.arange(1, MAX_HORIZON + 1), n)
    start = day + dt.timedelta(days=1)
    production = (
        series.loc[np.repeat(np.arange(n), MAX_HORIZON)]
        .reset_index(drop=True)
        .assign(
            horizon_days=h,
            period_start=start,
            period_end=[start + dt.timedelta(days=int(d) - 1) for d in h],
            forecast_units=point.ravel(),
            lower_units=lower.ravel(),
            upper_units=upper.ravel(),
            interval_level=level,
            method=METHOD,
            trained_through=day,
        )
    )
    history = production[production["horizon_days"].isin(CHECKED_HORIZONS)].assign(
        issued_on=day
    )
    return production, history.reset_index(drop=True)


def refresh(client, day: dt.date, reset_history: bool = False) -> int:
    """Publish forecasts as of `day`. reset_history=True starts a new replay: past forecasts
    and monitoring results are dropped."""
    if reset_history:
        client.query(f"DROP TABLE IF EXISTS `{bq.DATASET}.monitoring`").result()
    matrix = DemandMatrix.from_long(bq.load_sales(client, end=day), end=day)
    inputs = gbm.Inputs.build(matrix, bq.load_calendar(client), bq.load_prices(client))
    series, groups = warehouse_groups(matrix, store_to_warehouse(client))
    point, errors, _ = gbm_totals(inputs, len(matrix.days) - 1, groups)
    level = calibrated_level(client)
    production, history = forecast_frames(
        series, point, *interval(point, errors, level), day, level
    )
    bq.write_table(
        client,
        production,
        "production_forecasts",
        f"Forecast of total units over the next 1 to 28 days after {day}, per product and "
        "store or warehouse, with a calibrated interval. Served by the forecasting agent. "
        "Refreshed daily by the replay (distributeur/forecast/refresh.py).",
    )
    bq.write_table(
        client,
        history,
        "forecast_history",
        "Every 7 and 28-day forecast issued by the refresh, kept to be checked "
        "against the sales that followed (distributeur/forecast/monitoring.py).",
        append=not reset_history,
    )
    return len(production)
