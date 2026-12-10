"""BigQuery access for forecasting, as the forecast-rw service account.

forecast-rw reads m5 and sim and writes only to the `forecast` dataset. Set
FORECAST_SERVICE_ACCOUNT to an empty string to run with your own credentials instead.
"""

from __future__ import annotations

import os

import pandas as pd

PROJECT = "sca-retail-lilia"
LOCATION = "EU"
DATASET = f"{PROJECT}.forecast"
DEFAULT_SERVICE_ACCOUNT = f"forecast-rw@{PROJECT}.iam.gserviceaccount.com"

SALES_SQL = f"""
SELECT date, store_id, item_id, dept_id, cat_id, units
FROM `{PROJECT}.m5.sales`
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


def load_sales(client) -> pd.DataFrame:
    job = client.query(SALES_SQL, job_config=_labels())
    return job.to_dataframe()


def write_table(client, frame: pd.DataFrame, table: str, description: str) -> str:
    """Replace forecast.<table> with the frame."""
    from google.cloud import bigquery

    table_id = f"{DATASET}.{table}"
    config = bigquery.LoadJobConfig(
        write_disposition="WRITE_TRUNCATE", labels={"agent": "forecast"}
    )
    client.load_table_from_dataframe(frame, table_id, job_config=config).result()
    tbl = client.get_table(table_id)
    tbl.description = description
    client.update_table(tbl, ["description"])
    return table_id


def _labels():
    from google.cloud import bigquery

    return bigquery.QueryJobConfig(labels={"agent": "forecast"})
