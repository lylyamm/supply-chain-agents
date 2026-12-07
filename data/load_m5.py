"""Load a reproducible subset of the M5 (Walmart) dataset into BigQuery.

Usage:
    uv run data/load_m5.py                 # build the subset and (re)create the BigQuery tables
    uv run data/load_m5.py --dry-run       # build the subset locally, print stats, touch nothing in GCP

The script is idempotent: every run deletes and recreates the three tables, so the
BigQuery state always matches the code and the raw archive.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW_ZIP = Path(__file__).parent / "raw" / "m5-forecasting-accuracy.zip"
# Fingerprint of the archive downloaded from Kaggle on 2026-12-07.
# A mismatch means the input changed and the tables would no longer be reproducible.
RAW_SHA256 = "0349ba38a2efd30d0f5acc6394c1110e140e1a990c650d7b5ca44c5b25dd12f5"

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
ACTIVE_WINDOW_DAYS = 28


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default=None, help="GCP project id (default: gcloud ADC project)")
    parser.add_argument("--dataset", default="m5", help="BigQuery dataset name")
    parser.add_argument("--location", default="EU", help="BigQuery dataset location")
    parser.add_argument("--state", default="CA", choices=["CA", "TX", "WI"], help="US state to keep")
    parser.add_argument("--n-items", type=int, default=300, help="Number of products to sample")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for product sampling")
    parser.add_argument("--dry-run", action="store_true", help="Build the subset without calling BigQuery")
    return parser.parse_args()


def check_archive(path: Path) -> None:
    if not path.exists():
        sys.exit(f"Missing {path}. Download it from Kaggle (see data/SOURCES.md).")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != RAW_SHA256:
        sys.exit(f"Unexpected sha256 for {path.name}: {digest}")


def read_csv(archive: zipfile.ZipFile, name: str, **kwargs) -> pd.DataFrame:
    with archive.open(name) as f:
        return pd.read_csv(f, **kwargs)


def sample_items(wide: pd.DataFrame, day_cols: list[str], n_items: int, seed: int) -> list[str]:
    """Stratified sample of products, proportional to department size.

    Only products sold at least once in the state during the last ACTIVE_WINDOW_DAYS days
    are eligible: replenishment only makes sense for products still on the shelf.
    """
    recent = wide[day_cols[-ACTIVE_WINDOW_DAYS:]].sum(axis=1)
    per_item = wide[["item_id", "dept_id"]].assign(recent=recent).groupby(["item_id", "dept_id"], as_index=False)["recent"].sum()
    eligible = per_item[per_item["recent"] > 0]

    # Largest-remainder allocation so the total is exactly n_items.
    sizes = eligible["dept_id"].value_counts().sort_index()
    quotas = sizes / sizes.sum() * n_items
    alloc = np.floor(quotas).astype(int)
    remainder = n_items - alloc.sum()
    alloc[(quotas - alloc).sort_values(ascending=False).index[:remainder]] += 1

    rng = np.random.default_rng(seed)
    picked: list[str] = []
    for dept, k in alloc.items():
        candidates = np.sort(eligible.loc[eligible["dept_id"] == dept, "item_id"].to_numpy())
        picked.extend(rng.choice(candidates, size=k, replace=False).tolist())
    return sorted(picked)


def build_tables(state: str, n_items: int, seed: int) -> dict[str, pd.DataFrame]:
    with zipfile.ZipFile(RAW_ZIP) as archive:
        calendar = read_csv(archive, "calendar.csv", parse_dates=["date"])
        day_cols = calendar["d"].iloc[:1941].tolist()  # evaluation file covers d_1..d_1941
        wide = read_csv(
            archive,
            "sales_train_evaluation.csv",
            dtype={**{c: "string" for c in ID_COLS}, **{d: "int16" for d in day_cols}},
        )
        wide = wide[wide["state_id"] == state].reset_index(drop=True)
        items = sample_items(wide, day_cols, n_items, seed)
        wide = wide[wide["item_id"].isin(items)]

        prices = read_csv(archive, "sell_prices.csv", dtype={"store_id": "string", "item_id": "string"})

    # Wide (one column per day) -> long (one row per product x store x day).
    sales = wide.melt(id_vars=ID_COLS, value_vars=day_cols, var_name="d", value_name="units")
    sales = sales.merge(calendar[["d", "date"]], on="d", how="left")
    # Drop days before a product's first sale in a store: the product was not listed yet,
    # so those zeros are not demand and would bias forecasts downwards.
    sales = sales.sort_values(["store_id", "item_id", "date"])
    started = sales.groupby(["store_id", "item_id"])["units"].cumsum() > 0
    sales = sales[started]
    sales = sales[["date", "store_id", "item_id", "dept_id", "cat_id", "units"]].reset_index(drop=True)
    sales["units"] = sales["units"].astype("int64")

    prices = prices[prices["store_id"].str.startswith(state) & prices["item_id"].isin(items)]
    prices = prices.reset_index(drop=True)

    calendar = calendar.rename(columns={f"snap_{state}": "snap"})
    calendar = calendar[
        ["date", "d", "wm_yr_wk", "weekday", "wday", "month", "year",
         "event_name_1", "event_type_1", "event_name_2", "event_type_2", "snap"]
    ]
    calendar["snap"] = calendar["snap"].astype(bool)

    return {"sales": sales, "calendar": calendar, "prices": prices}


def load_to_bigquery(tables: dict[str, pd.DataFrame], project: str | None, dataset: str, location: str) -> None:
    from google.cloud import bigquery

    client = bigquery.Client(project=project, location=location)
    dataset_ref = bigquery.Dataset(f"{client.project}.{dataset}")
    dataset_ref.location = location
    client.create_dataset(dataset_ref, exists_ok=True)

    schemas = {
        "sales": [
            bigquery.SchemaField("date", "DATE", mode="REQUIRED"),
            bigquery.SchemaField("store_id", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("item_id", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("dept_id", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("cat_id", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("units", "INT64", mode="REQUIRED"),
        ],
        "calendar": [
            bigquery.SchemaField("date", "DATE", mode="REQUIRED"),
            bigquery.SchemaField("d", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("wm_yr_wk", "INT64", mode="REQUIRED"),
            bigquery.SchemaField("weekday", "STRING"),
            bigquery.SchemaField("wday", "INT64"),
            bigquery.SchemaField("month", "INT64"),
            bigquery.SchemaField("year", "INT64"),
            bigquery.SchemaField("event_name_1", "STRING"),
            bigquery.SchemaField("event_type_1", "STRING"),
            bigquery.SchemaField("event_name_2", "STRING"),
            bigquery.SchemaField("event_type_2", "STRING"),
            bigquery.SchemaField("snap", "BOOL"),
        ],
        "prices": [
            bigquery.SchemaField("store_id", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("item_id", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("wm_yr_wk", "INT64", mode="REQUIRED"),
            bigquery.SchemaField("sell_price", "FLOAT64", mode="REQUIRED"),
        ],
    }

    for name, df in tables.items():
        table_id = f"{client.project}.{dataset}.{name}"
        # Delete first: WRITE_TRUNCATE cannot change partitioning, and "from scratch" must mean it.
        client.delete_table(table_id, not_found_ok=True)
        job_config = bigquery.LoadJobConfig(schema=schemas[name], write_disposition="WRITE_TRUNCATE")
        if name == "sales":
            job_config.time_partitioning = bigquery.TimePartitioning(
                type_=bigquery.TimePartitioningType.MONTH, field="date"
            )
            job_config.clustering_fields = ["store_id", "item_id"]
        client.load_table_from_dataframe(df, table_id, job_config=job_config).result()
        table = client.get_table(table_id)
        print(f"Loaded {table.num_rows:>9,} rows into {table_id} ({table.num_bytes / 1e6:.1f} MB)")

    check_query(client, dataset, tables["sales"])


def check_query(client, dataset: str, sales: pd.DataFrame) -> None:
    """Definition of done: daily sales of one product in one store."""
    from google.cloud import bigquery

    store_id, item_id = sales.iloc[0][["store_id", "item_id"]]
    sql = f"""
        SELECT date, units
        FROM `{client.project}.{dataset}.sales`
        WHERE store_id = @store_id AND item_id = @item_id
          AND date BETWEEN '2016-04-01' AND '2016-04-30'
        ORDER BY date
    """
    params = [
        bigquery.ScalarQueryParameter("store_id", "STRING", store_id),
        bigquery.ScalarQueryParameter("item_id", "STRING", item_id),
    ]
    dry = client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params, dry_run=True))
    print(f"Check query for {item_id} @ {store_id}: {dry.total_bytes_processed / 1e6:.2f} MB scanned")
    rows = client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
    for row in list(rows)[:5]:
        print(f"  {row.date}  {row.units}")


def main() -> None:
    args = parse_args()
    check_archive(RAW_ZIP)
    tables = build_tables(args.state, args.n_items, args.seed)
    sales = tables["sales"]
    print(
        f"Subset: state={args.state}, {sales['item_id'].nunique()} products, "
        f"{sales['store_id'].nunique()} stores, {sales['date'].min():%Y-%m-%d} to {sales['date'].max():%Y-%m-%d}"
    )
    for name, df in tables.items():
        print(f"  {name:<9}{len(df):>10,} rows  {df.memory_usage(deep=True).sum() / 1e6:7.1f} MB in memory")
    print("  products per department:", sales.groupby("dept_id")["item_id"].nunique().to_dict())

    if args.dry_run:
        print("Dry run: nothing sent to BigQuery.")
        return
    load_to_bigquery(tables, args.project, args.dataset, args.location)


if __name__ == "__main__":
    main()
