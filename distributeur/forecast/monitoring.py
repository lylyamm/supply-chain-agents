"""Monitoring: were the forecasts issued 7 and 28 days ago right?

Run by the replay on each cycle day (daily by default), before the refresh. For each checked horizon it takes the
forecasts issued that many days ago (`forecast.forecast_history`), the sales revealed since
(`live.sales`, warehouses = sum of their stores) and computes, overall and per group, the same
metrics as the evaluation protocol: WAPE, bias and interval coverage. It also checks that the
data is fresh. Results go to `forecast.monitoring`, one row per check and group, with an
alert when a rule is broken.

Alert rules (thresholds below):
- coverage of the interval under 80% (it was calibrated for about 90%);
- bias beyond +/-15% (systematic over or under-forecasting);
- WAPE more than 25% above the reference measured on the test month;
- missing data: the clock day has no sales rows, or the newest sales are older than the clock.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import bq

MIN_COVERAGE = 0.80
MAX_ABS_BIAS = 0.15
MAX_WAPE_RATIO = 1.25

CHECK_SQL = f"""
WITH f AS (
  SELECT item_id, location_id, location_type, forecast_units, lower_units, upper_units
  FROM `{bq.DATASET}.forecast_history`
  WHERE issued_on = @issued AND horizon_days = @horizon
),
s AS (
  SELECT store_id, item_id, SUM(units) AS units
  FROM `{bq.PROJECT}.live.sales`
  WHERE date > @issued AND date <= @day
  GROUP BY store_id, item_id
),
a AS (
  SELECT item_id, store_id AS location_id, units FROM s
  UNION ALL
  SELECT s.item_id, l.warehouse_id, SUM(s.units)
  FROM s JOIN `{bq.PROJECT}.sim.locations` AS l ON l.location_id = s.store_id
  GROUP BY s.item_id, l.warehouse_id
)
SELECT f.item_id, f.location_id, f.location_type, f.forecast_units, f.lower_units,
       f.upper_units, SPLIT(f.item_id, '_')[OFFSET(0)] AS cat_id,
       COALESCE(a.units, 0) AS actual_units
FROM f LEFT JOIN a USING (item_id, location_id)
"""

FRESHNESS_SQL = f"""
SELECT MAX(date) AS newest, COUNTIF(date = @day) AS rows_on_day
FROM `{bq.PROJECT}.live.sales`
WHERE date > DATE_SUB(@day, INTERVAL 7 DAY)
"""

REFERENCE_SQL = f"""
SELECT location_type, horizon_days, wape
FROM `{bq.DATASET}.calibration_reference`
"""


def summarize(frame: pd.DataFrame) -> list[dict]:
    """Metrics overall, per location type and per category."""
    groups = {"all": np.ones(len(frame), bool)}
    for col in ("location_type", "cat_id"):
        groups |= {v: (frame[col] == v).to_numpy() for v in sorted(frame[col].unique())}
    rows = []
    for name, mask in groups.items():
        g = frame[mask]
        actual, point = (
            g["actual_units"].to_numpy(float),
            g["forecast_units"].to_numpy(float),
        )
        inside = (actual >= g["lower_units"]) & (actual <= g["upper_units"])
        total = actual.sum()
        rows.append(
            {
                "group": name,
                "series": len(g),
                "actual_units": float(total),
                "wape": float(np.abs(actual - point).sum() / total) if total else None,
                "bias": float((point - actual).sum() / total) if total else None,
                "coverage": float(inside.mean()),
            }
        )
    return rows


def alerts_for(row: dict, reference_wape: float | None) -> list[str]:
    alerts = []
    if row["coverage"] < MIN_COVERAGE:
        alerts.append(f"coverage {row['coverage']:.0%} < {MIN_COVERAGE:.0%}")
    if row["bias"] is not None and abs(row["bias"]) > MAX_ABS_BIAS:
        alerts.append(f"bias {row['bias']:+.1%} beyond +/-{MAX_ABS_BIAS:.0%}")
    if reference_wape and row["wape"] and row["wape"] > MAX_WAPE_RATIO * reference_wape:
        alerts.append(
            f"WAPE {row['wape']:.0%} > {MAX_WAPE_RATIO:.2f} x reference {reference_wape:.0%}"
        )
    return alerts


def freshness_alerts(
    newest: dt.date | None, rows_on_day: int, day: dt.date
) -> list[str]:
    alerts = []
    if newest is None or newest < day:
        alerts.append(f"stale data: newest sales {newest}, clock {day}")
    if rows_on_day == 0:
        alerts.append(f"no sales rows for {day}")
    return alerts


def check(client, day: dt.date) -> str:
    """Check the forecasts due on `day`, append the results, return a one-line summary."""
    from google.cloud import bigquery

    def params(**kw):
        types = {dt.date: "DATE", int: "INT64"}
        return bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter(k, types[type(v)], v)
                for k, v in kw.items()
            ],
            labels={"agent": "forecast"},
        )

    fresh = next(iter(client.query(FRESHNESS_SQL, job_config=params(day=day)).result()))
    data_alerts = freshness_alerts(fresh["newest"], fresh["rows_on_day"], day)
    try:
        reference = {
            (r["location_type"], r["horizon_days"]): r["wape"]
            for r in client.query(REFERENCE_SQL).result()
        }
    except Exception:  # noqa: BLE001 - no reference yet
        reference = {}

    out, summary = [], []
    for horizon in (7, 28):
        issued = day - dt.timedelta(days=horizon)
        frame = client.query(
            CHECK_SQL, job_config=params(issued=issued, horizon=horizon, day=day)
        ).to_dataframe()
        if frame.empty:
            continue
        for row in summarize(frame):
            ref = reference.get((row["group"], horizon)) or reference.get(
                ("store", horizon)
            )
            alerts = alerts_for(
                row, ref if row["group"] in ("all", "store", "warehouse") else None
            )
            if row["group"] == "all":
                alerts += data_alerts
                summary.append(
                    f"{horizon} d: WAPE {row['wape']:.0%}, bias {row['bias']:+.0%}, "
                    f"coverage {row['coverage']:.0%}"
                    + (f" ALERT {'; '.join(alerts)}" if alerts else "")
                )
            out.append(
                row
                | {
                    "checked_on": day,
                    "issued_on": issued,
                    "horizon_days": horizon,
                    "alerts": "; ".join(alerts) or None,
                }
            )
    if out:
        bq.write_table(
            client,
            # Explicit string type: with no alert in the first rows, the column would load as INT64.
            pd.DataFrame(out).astype({"alerts": "string", "group": "string"}),
            "monitoring",
            "Daily checks of the served forecasts against the sales that followed: WAPE, "
            "bias, interval coverage and alerts (distributeur/forecast/monitoring.py).",
            append=True,
        )
    elif data_alerts:
        summary.append("ALERT " + "; ".join(data_alerts))
    return " | ".join(summary) or "nothing due yet"
