"""BigQuery ML ARIMA_PLUS: one model per fold, one time series per store x item.

The model is trained inside BigQuery on the days up to the fold's origin, then
ML.FORECAST returns 28 days with a 90% prediction interval. Nothing is computed in Python
except aligning the forecasts with the demand matrix to score them.

Cost control: every statement runs with a byte cap (maximum_bytes_billed). BigQuery refuses
a job that would bill more instead of running it, so the cap is a hard limit, not an estimate.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .bq import DATASET, PROJECT
from .protocol import INTERVAL_LEVEL, MAX_HORIZON, DemandMatrix, Fold

# Hard cap per statement. Training reads about 40 MB of sales; the cap leaves room for the
# auto-ARIMA search and stays far below the 1 EUR budget even at BigQuery ML's own rate.
MAX_BYTES_BILLED = 800 * 1024**2

MODEL_OPTIONS = {
    "model_type": "'ARIMA_PLUS'",
    "time_series_timestamp_col": "'date'",
    "time_series_data_col": "'units'",
    "time_series_id_col": "['store_id', 'item_id']",
    "data_frequency": "'DAILY'",
    "horizon": str(MAX_HORIZON),
    "auto_arima": "TRUE",
    "holiday_region": "'US'",
    "clean_spikes_and_dips": "TRUE",
    "adjust_step_changes": "TRUE",
}


def model_id(fold: Fold, level: str = "item_store") -> str:
    return f"{DATASET}.arima_{level}_{fold.name}"


def create_model_sql(fold: Fold) -> str:
    options = ",\n  ".join(f"{k} = {v}" for k, v in MODEL_OPTIONS.items())
    return f"""
CREATE OR REPLACE MODEL `{model_id(fold)}`
OPTIONS (
  {options}
) AS
SELECT date, store_id, item_id, units
FROM `{PROJECT}.live.sales`
WHERE date <= DATE '{fold.origin.isoformat()}'
"""


def forecast_sql(fold: Fold) -> str:
    return f"""
SELECT store_id, item_id, DATE(forecast_timestamp) AS date,
       GREATEST(forecast_value, 0) AS forecast,
       GREATEST(prediction_interval_lower_bound, 0) AS lower,
       GREATEST(prediction_interval_upper_bound, 0) AS upper
FROM ML.FORECAST(MODEL `{model_id(fold)}`,
                 STRUCT({MAX_HORIZON} AS horizon, {INTERVAL_LEVEL} AS confidence_level))
"""


@dataclass
class JobStats:
    statement: str
    seconds: float
    bytes_billed: int


def run(client, sql: str, statement: str) -> tuple[object, JobStats]:
    from google.cloud import bigquery

    config = bigquery.QueryJobConfig(
        maximum_bytes_billed=MAX_BYTES_BILLED, labels={"agent": "forecast"}
    )
    started = dt.datetime.now()
    job = client.query(sql, job_config=config)
    job.result()
    seconds = (dt.datetime.now() - started).total_seconds()
    return job, JobStats(statement, seconds, job.total_bytes_billed or 0)


def align(
    frame: pd.DataFrame, matrix: DemandMatrix, fold: Fold
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forecast rows -> (point, lower, upper) arrays in the matrix's series and day order.

    A series ARIMA could not forecast (none expected) is filled with zeros and counted as a miss.
    """
    days = pd.date_range(fold.first_day, periods=MAX_HORIZON, freq="D")
    index = pd.MultiIndex.from_frame(matrix.series[["store_id", "item_id"]])
    out = []
    for col in ("forecast", "lower", "upper"):
        wide = frame.assign(date=pd.to_datetime(frame["date"])).pivot_table(
            index=["store_id", "item_id"], columns="date", values=col, aggfunc="sum"
        )
        wide = wide.reindex(index=index, columns=days).fillna(0.0)
        out.append(wide.to_numpy(dtype=float))
    return tuple(out)
