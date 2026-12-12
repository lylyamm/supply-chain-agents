"""BigQuery access for forecasting, as the forecast-rw service account.

forecast-rw reads live and sim and writes only to the `forecast` dataset. Set
FORECAST_SERVICE_ACCOUNT to an empty string to run with your own credentials instead.
"""

from __future__ import annotations

import os

import pandas as pd

PROJECT = "sca-retail-lilia"
LOCATION = "EU"
DATASET = f"{PROJECT}.forecast"
DEFAULT_SERVICE_ACCOUNT = f"forecast-rw@{PROJECT}.iam.gserviceaccount.com"

# The agents and the forecasts read `live`, the sales revealed so far by the replay.
# `m5` holds the future and is read only by the replay job.
SALES_SQL = f"""
SELECT date, store_id, item_id, dept_id, cat_id, units
FROM `{PROJECT}.live.sales`
WHERE date <= @end
"""
CLOCK_SQL = f"SELECT today FROM `{PROJECT}.live.clock`"
CALENDAR_SQL = f"""
SELECT date, wm_yr_wk, event_name_1, event_type_1, event_name_2, snap
FROM `{PROJECT}.live.calendar`
"""
PRICES_SQL = f"""
SELECT store_id, item_id, wm_yr_wk, sell_price
FROM `{PROJECT}.live.prices`
"""


def make_client():
    import google.auth
    from google.auth import impersonated_credentials
    from google.cloud import bigquery

    account = os.environ.get("FORECAST_SERVICE_ACCOUNT", DEFAULT_SERVICE_ACCOUNT)
    credentials = None
    if account:
        source, _ = google.auth.default()
        credentials = impersonated_credentials.Credentials(
            source_credentials=source,
            target_principal=account,
            target_scopes=["https://www.googleapis.com/auth/bigquery"],
        )
    return bigquery.Client(project=PROJECT, location=LOCATION, credentials=credentials)


def load_sales(client, end=None) -> pd.DataFrame:
    """Daily sales from live.sales up to `end` (default: the protocol's history end)."""
    from google.cloud import bigquery

    from .protocol import HISTORY_END

    config = _labels()
    config.query_parameters = [
        bigquery.ScalarQueryParameter("end", "DATE", end or HISTORY_END)
    ]
    return client.query(SALES_SQL, job_config=config).to_dataframe()


def load_calendar(client) -> pd.DataFrame:
    """The whole calendar: it is known in advance, beyond the clock."""
    return client.query(CALENDAR_SQL, job_config=_labels()).to_dataframe()


def load_prices(client) -> pd.DataFrame:
    """Weekly shelf prices up to the week of the clock."""
    return client.query(PRICES_SQL, job_config=_labels()).to_dataframe()


def replay_today(client):
    """The replay clock: the last day of sales the agents may see."""
    return next(iter(client.query(CLOCK_SQL, job_config=_labels()).result()))["today"]


def write_table(
    client, frame: pd.DataFrame, table: str, description: str, append: bool = False
) -> str:
    """Replace forecast.<table> with the frame, or append to it."""
    from google.cloud import bigquery

    table_id = f"{DATASET}.{table}"
    config = bigquery.LoadJobConfig(
        write_disposition="WRITE_APPEND" if append else "WRITE_TRUNCATE",
        labels={"agent": "forecast"},
    )
    client.load_table_from_dataframe(frame, table_id, job_config=config).result()
    tbl = client.get_table(table_id)
    tbl.description = description
    client.update_table(tbl, ["description"])
    return table_id


def _labels():
    from google.cloud import bigquery

    return bigquery.QueryJobConfig(labels={"agent": "forecast"})
