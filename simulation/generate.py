"""Generate the simulated supply chain layer that M5 does not provide.

M5 only has sales and prices. Replenishment decisions also need a network (warehouses,
lanes), suppliers (lead times, minimum order quantities, costs), starting inventory,
capacities and cost parameters. This script generates them deterministically from a
fixed seed and the real M5 demand, then loads them into a separate BigQuery dataset
(`sim`), so simulated data is never mistaken for observed data.

Usage:
    uv run simulation/generate.py                    # read M5 from BigQuery, (re)create the sim tables
    uv run simulation/generate.py --dry-run          # same inputs, print the tables, touch nothing
    uv run simulation/generate.py --source zip --dry-run   # offline: rebuild M5 from data/raw
"""

from __future__ import annotations

import argparse
import importlib.util
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Assumptions. Every number here is documented in DECISIONS.md.
# ---------------------------------------------------------------------------

SEED = 20161
START_DATE = date(
    2016, 1, 2
)  # first day of Walmart week 11549; history before, simulation after
DEMAND_WINDOW_DAYS = (
    28  # reference demand = mean daily units over the 4 weeks before START_DATE
)

WAREHOUSES = {
    # warehouse_id: (stores served, transit days to each store)
    "WH_NORTH": {"CA_1": 1, "CA_2": 1},
    "WH_SOUTH": {"CA_3": 1, "CA_4": 2},
}
WAREHOUSE_CAPACITY_DAYS = 35  # warehouse capacity = 35 days of the demand it serves
INTER_WAREHOUSE_TRANSIT_DAYS = 2
COST_PER_UNIT_WAREHOUSE_TO_STORE = 0.10  # USD
COST_PER_UNIT_INTER_WAREHOUSE = (
    0.30  # USD, transfers are possible but deliberately more expensive
)

COST_RATIO = 0.60  # reference unit cost = 60% of the shelf price (40% gross margin)
HOLDING_RATE_PER_YEAR = 0.25  # holding cost = 25% of unit cost per year

STORE_COVER_DAYS = (2, 12)  # starting store stock, uniform days of cover
WAREHOUSE_COVER_DAYS = (7, 28)  # starting warehouse stock, uniform days of cover
STORE_SHELF_DAYS = (
    14  # store shelf capacity per product = 14 days of demand, at least 2 case packs
)


@dataclass(frozen=True)
class SupplierProfile:
    supplier_id: str
    profile: str
    lead_time_mean_days: float
    lead_time_std_days: float
    on_time_rate: float
    cost_factor: float  # applied to the reference unit cost
    moq_case_packs: int
    weekly_capacity_units: int | None
    offer_probability: float  # share of products this supplier offers


SUPPLIERS = [
    SupplierProfile(
        "SUP_LOWCOST", "cheap but slow", 14.0, 4.0, 0.80, 0.90, 20, None, 0.80
    ),
    SupplierProfile(
        "SUP_RELIABLE", "expensive but reliable", 4.0, 0.5, 0.98, 1.10, 2, None, 0.70
    ),
    SupplierProfile(
        "SUP_LIMITED", "limited capacity", 7.0, 2.0, 0.90, 1.00, 5, 3000, 0.60
    ),
]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def read_inputs_from_bigquery(project: str | None, location: str, m5_dataset: str):
    """Read only the slices of M5 that the generator needs (a few MB scanned)."""
    from google.cloud import bigquery

    client = bigquery.Client(project=project, location=location)
    window_start = START_DATE - timedelta(days=DEMAND_WINDOW_DAYS)
    params = [
        bigquery.ScalarQueryParameter("window_start", "DATE", window_start),
        bigquery.ScalarQueryParameter("start", "DATE", START_DATE),
    ]
    config = bigquery.QueryJobConfig(query_parameters=params)
    sales = client.query(
        f"""
        SELECT store_id, item_id, units
        FROM `{client.project}.{m5_dataset}.sales`
        WHERE date >= @window_start AND date < @start
        """,
        job_config=config,
    ).to_dataframe()
    # Every sampled product was sold in the last 28 days of M5, so the last month partition
    # lists them all: this avoids scanning the whole sales table.
    items = client.query(
        f"""
        SELECT DISTINCT item_id, dept_id, cat_id
        FROM `{client.project}.{m5_dataset}.sales`
        WHERE date >= '2016-04-25'
        """
    ).to_dataframe()
    prices = client.query(
        f"SELECT store_id, item_id, wm_yr_wk, sell_price FROM `{client.project}.{m5_dataset}.prices`"
    ).to_dataframe()
    calendar = client.query(
        f"SELECT CAST(date AS STRING) AS date, wm_yr_wk FROM `{client.project}.{m5_dataset}.calendar`"
    ).to_dataframe()
    return client, sales, items, prices, calendar


def read_inputs_from_zip():
    """Offline path: rebuild the same M5 subset from the raw archive with data/load_m5.py."""
    spec = importlib.util.spec_from_file_location(
        "load_m5", REPO_ROOT / "data" / "load_m5.py"
    )
    load_m5 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(load_m5)
    load_m5.check_archive(load_m5.RAW_ZIP)
    tables = load_m5.build_tables("CA", 300, 42)
    sales = tables["sales"]
    items = sales[["item_id", "dept_id", "cat_id"]].drop_duplicates()
    window_start = pd.Timestamp(START_DATE - timedelta(days=DEMAND_WINDOW_DAYS))
    sales = sales[
        (sales["date"] >= window_start) & (sales["date"] < pd.Timestamp(START_DATE))
    ]
    return (
        None,
        sales,
        items,
        tables["prices"],
        tables["calendar"][["date", "wm_yr_wk"]],
    )


# ---------------------------------------------------------------------------
# Generation (pure functions of the inputs and the seed)
# ---------------------------------------------------------------------------


def reference_demand(sales: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Mean daily units per store x product over the window. Days without a row count as zero."""
    stores = sorted(s for served in WAREHOUSES.values() for s in served)
    grid = pd.MultiIndex.from_product(
        [stores, sorted(items["item_id"])], names=["store_id", "item_id"]
    )
    totals = (
        sales.groupby(["store_id", "item_id"])["units"]
        .sum()
        .reindex(grid, fill_value=0)
    )
    return (totals / DEMAND_WINDOW_DAYS).rename("avg_daily_demand").reset_index()


def reference_prices(
    prices: pd.DataFrame, calendar: pd.DataFrame, items: pd.DataFrame
) -> pd.Series:
    """Median shelf price across stores in the last week before START_DATE.

    Products not listed yet fall back to their first known price.
    """
    cal = calendar.assign(date=pd.to_datetime(calendar["date"]))
    last_week = cal.loc[cal["date"] < pd.Timestamp(START_DATE), "wm_yr_wk"].max()
    before = prices[prices["wm_yr_wk"] <= last_week]
    latest = before[
        before["wm_yr_wk"] == before.groupby("item_id")["wm_yr_wk"].transform("max")
    ]
    ref = latest.groupby("item_id")["sell_price"].median()
    first = prices.sort_values("wm_yr_wk").groupby("item_id")["sell_price"].first()
    return ref.reindex(sorted(items["item_id"])).fillna(first).rename("reference_price")


def case_pack_for(daily_demand_per_store: float) -> int:
    if daily_demand_per_store < 0.5:
        return 6
    if daily_demand_per_store < 3:
        return 12
    return 24


def round_up_to(value: float, multiple: int) -> int:
    return int(np.ceil(value / multiple) * multiple)


def generate(
    sales, items, prices, calendar, seed: int = SEED
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    items = (
        items.drop_duplicates("item_id").sort_values("item_id").reset_index(drop=True)
    )
    demand = reference_demand(sales, items)
    store_to_wh = {s: wh for wh, served in WAREHOUSES.items() for s in served}
    demand["warehouse_id"] = demand["store_id"].map(store_to_wh)

    # Products: case pack, reference price and unit cost, cost parameters.
    per_store = demand.groupby("item_id")["avg_daily_demand"].mean()
    product = items.set_index("item_id")
    product["reference_price"] = reference_prices(prices, calendar, items)
    product["case_pack"] = per_store.reindex(product.index).map(case_pack_for)
    product["reference_unit_cost"] = (product["reference_price"] * COST_RATIO).round(2)
    product["holding_cost_per_unit_day"] = (
        product["reference_unit_cost"] * HOLDING_RATE_PER_YEAR / 365
    ).round(5)
    product["stockout_cost_per_unit"] = (
        product["reference_price"] - product["reference_unit_cost"]
    ).round(2)
    product = product.reset_index()

    # Locations.
    wh_demand = demand.groupby("warehouse_id")["avg_daily_demand"].sum()
    locations = [
        {
            "location_id": wh,
            "location_type": "warehouse",
            "warehouse_id": None,
            "capacity_units": round_up_to(
                wh_demand[wh] * WAREHOUSE_CAPACITY_DAYS, 1000
            ),
        }
        for wh in WAREHOUSES
    ] + [
        {
            "location_id": s,
            "location_type": "store",
            "warehouse_id": store_to_wh[s],
            "capacity_units": None,
        }
        for s in sorted(store_to_wh)
    ]
    locations = pd.DataFrame(locations)

    # Lanes: warehouse -> store, and warehouse <-> warehouse.
    lanes = [
        {
            "from_location": wh,
            "to_location": s,
            "lane_type": "replenishment",
            "transit_days": days,
            "cost_per_unit": COST_PER_UNIT_WAREHOUSE_TO_STORE,
        }
        for wh, served in WAREHOUSES.items()
        for s, days in served.items()
    ]
    for a in WAREHOUSES:
        for b in WAREHOUSES:
            if a != b:
                lanes.append(
                    {
                        "from_location": a,
                        "to_location": b,
                        "lane_type": "transfer",
                        "transit_days": INTER_WAREHOUSE_TRANSIT_DAYS,
                        "cost_per_unit": COST_PER_UNIT_INTER_WAREHOUSE,
                    }
                )
    lanes = pd.DataFrame(lanes)

    # Suppliers and their offers. Each product gets at least one supplier.
    suppliers = pd.DataFrame([s.__dict__ for s in SUPPLIERS]).drop(
        columns="offer_probability"
    )
    offers = []
    for _, p in product.iterrows():
        offered = [s for s in SUPPLIERS if rng.random() < s.offer_probability]
        if not offered:
            offered = [SUPPLIERS[rng.integers(len(SUPPLIERS))]]
        for s in offered:
            noise = rng.uniform(0.95, 1.05)
            offers.append(
                {
                    "supplier_id": s.supplier_id,
                    "item_id": p["item_id"],
                    "unit_cost": round(
                        p["reference_unit_cost"] * s.cost_factor * noise, 2
                    ),
                    "moq_units": s.moq_case_packs * int(p["case_pack"]),
                    "case_pack": int(p["case_pack"]),
                }
            )
    supplier_items = pd.DataFrame(offers)

    # Starting inventory: stores, then warehouses.
    demand = demand.merge(product[["item_id", "case_pack"]], on="item_id")
    store_cover = rng.uniform(*STORE_COVER_DAYS, size=len(demand))
    demand["capacity_units"] = [
        max(2 * cp, round_up_to(d * STORE_SHELF_DAYS, cp))
        for d, cp in zip(demand["avg_daily_demand"], demand["case_pack"])
    ]
    demand["on_hand_units"] = np.minimum(
        np.round(demand["avg_daily_demand"] * store_cover), demand["capacity_units"]
    ).astype(int)
    store_inv = demand.rename(columns={"store_id": "location_id"})[
        [
            "location_id",
            "item_id",
            "on_hand_units",
            "capacity_units",
            "avg_daily_demand",
        ]
    ]

    wh_item = demand.groupby(["warehouse_id", "item_id", "case_pack"], as_index=False)[
        "avg_daily_demand"
    ].sum()
    wh_cover = rng.uniform(*WAREHOUSE_COVER_DAYS, size=len(wh_item))
    wh_item["on_hand_units"] = [
        max(cp, round_up_to(d * c, cp))
        for d, c, cp in zip(wh_item["avg_daily_demand"], wh_cover, wh_item["case_pack"])
    ]
    wh_item["capacity_units"] = None
    wh_inv = wh_item.rename(columns={"warehouse_id": "location_id"})[store_inv.columns]

    inventory = pd.concat([store_inv, wh_inv], ignore_index=True)
    inventory["avg_daily_demand"] = inventory["avg_daily_demand"].round(4)
    inventory["capacity_units"] = inventory["capacity_units"].astype("Int64")
    inventory.insert(0, "as_of_date", START_DATE)  # python date -> BigQuery DATE

    parameters = pd.DataFrame(
        [
            ("seed", str(seed)),
            ("start_date", START_DATE.isoformat()),
            ("demand_window_days", str(DEMAND_WINDOW_DAYS)),
            ("cost_ratio", str(COST_RATIO)),
            ("holding_rate_per_year", str(HOLDING_RATE_PER_YEAR)),
            ("currency", "USD"),
        ],
        columns=["name", "value"],
    )

    product = product[
        [
            "item_id",
            "dept_id",
            "cat_id",
            "case_pack",
            "reference_price",
            "reference_unit_cost",
            "holding_cost_per_unit_day",
            "stockout_cost_per_unit",
        ]
    ]
    locations["capacity_units"] = locations["capacity_units"].astype("Int64")
    suppliers["weekly_capacity_units"] = suppliers["weekly_capacity_units"].astype(
        "Int64"
    )

    return {
        "parameters": parameters,
        "locations": locations,
        "lanes": lanes,
        "suppliers": suppliers,
        "products": product,
        "supplier_items": supplier_items,
        "initial_inventory": inventory,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def load_to_bigquery(
    client, tables: dict[str, pd.DataFrame], dataset: str, location: str
) -> None:
    from google.cloud import bigquery

    dataset_ref = bigquery.Dataset(f"{client.project}.{dataset}")
    dataset_ref.location = location
    dataset_ref.description = "Simulated supply chain layer generated by simulation/generate.py. Not observed data."
    client.create_dataset(dataset_ref, exists_ok=True)
    for name, df in tables.items():
        table_id = f"{client.project}.{dataset}.{name}"
        client.delete_table(table_id, not_found_ok=True)
        job_config = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
        client.load_table_from_dataframe(df, table_id, job_config=job_config).result()
        print(f"Loaded {client.get_table(table_id).num_rows:>6,} rows into {table_id}")


def summarize(tables: dict[str, pd.DataFrame]) -> None:
    for name, df in tables.items():
        print(f"{name:<18}{len(df):>6,} rows")
    print(tables["locations"].to_string(index=False))
    inv = tables["initial_inventory"]
    stores = inv[inv["location_id"].str.startswith("CA")]
    cover = stores["on_hand_units"] / stores["avg_daily_demand"].where(
        stores["avg_daily_demand"] > 0
    )
    print(
        f"Store series with less than 3 days of cover: {(cover < 3).sum()} of {cover.notna().sum()}"
    )
    wh = (
        inv[inv["location_id"].str.startswith("WH")]
        .groupby("location_id")["on_hand_units"]
        .sum()
    )
    cap = tables["locations"].set_index("location_id")["capacity_units"]
    for w, units in wh.items():
        print(f"{w}: {units:,} units on hand, {units / cap[w]:.0%} of capacity")
    print(
        "Offers per supplier:",
        tables["supplier_items"]["supplier_id"].value_counts().sort_index().to_dict(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--project", default=None, help="GCP project id (default: gcloud ADC project)"
    )
    parser.add_argument("--location", default="EU")
    parser.add_argument("--m5-dataset", default="m5")
    parser.add_argument(
        "--dataset", default="sim", help="Target BigQuery dataset for simulated tables"
    )
    parser.add_argument("--source", choices=["bigquery", "zip"], default="bigquery")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and print, do not write to BigQuery",
    )
    args = parser.parse_args()

    if args.source == "bigquery":
        client, sales, items, prices, calendar = read_inputs_from_bigquery(
            args.project, args.location, args.m5_dataset
        )
    else:
        client, sales, items, prices, calendar = read_inputs_from_zip()

    tables = generate(sales, items, prices, calendar)
    summarize(tables)
    if args.dry_run:
        print("Dry run: nothing written to BigQuery.")
        return
    if client is None:
        from google.cloud import bigquery

        client = bigquery.Client(project=args.project, location=args.location)
    load_to_bigquery(client, tables, args.dataset, args.location)


if __name__ == "__main__":
    main()
