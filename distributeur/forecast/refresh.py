"""Weekly refresh: recompute the served forecasts from the sales revealed so far.

Run by the replay every 7 days, as forecast-rw. It reads `live.sales` up to the given day,
uses the interval level calibrated by evals/forecast/build_production.py
(`forecast.calibration`), and writes:
- `forecast.production_forecasts`: what the forecasting agent serves now (replaced);
- `forecast.forecast_history`: the 7 and 28-day forecasts issued that day (appended), so
  that monitoring can check them once the days have passed.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from . import bq
from .production import totals_with_interval, with_warehouses
from .protocol import MAX_HORIZON, DemandMatrix

METHOD = "moving_average_28d"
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


def forecast_frames(series, units, day: dt.date, level: float):
    """(production rows for h = 1..28, history rows for the checked horizons)."""
    point, lower, upper = totals_with_interval(units, level)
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
    series, units = with_warehouses(matrix, store_to_warehouse(client))
    production, history = forecast_frames(series, units, day, calibrated_level(client))
    bq.write_table(
        client,
        production,
        "production_forecasts",
        f"Forecast of total units over the next 1 to 28 days after {day}, per product and "
        "store or warehouse, with a calibrated interval. Served by the forecasting agent. "
        "Refreshed weekly by the replay (distributeur/forecast/refresh.py).",
    )
    bq.write_table(
        client,
        history,
        "forecast_history",
        "Every 7 and 28-day forecast issued by the weekly refresh, kept to be checked "
        "against the sales that followed (distributeur/forecast/monitoring.py).",
        append=not reset_history,
    )
    return len(production)
