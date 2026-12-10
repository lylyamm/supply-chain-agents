"""Tests for simulation/generate.py on a small synthetic M5-like input (no GCP, no raw data)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "generate", Path(__file__).resolve().parents[1] / "simulation" / "generate.py"
)
generate = importlib.util.module_from_spec(spec)
sys.modules["generate"] = generate  # required by dataclasses when loading by path
spec.loader.exec_module(generate)

STORES = ["CA_1", "CA_2", "CA_3", "CA_4"]


@pytest.fixture(scope="module")
def inputs():
    rng = np.random.default_rng(0)
    items = pd.DataFrame(
        {
            "item_id": [f"FOODS_1_{i:03d}" for i in range(20)],
            "dept_id": "FOODS_1",
            "cat_id": "FOODS",
        }
    )
    dates = pd.date_range(
        end=pd.Timestamp(generate.START_DATE) - pd.Timedelta(days=1), periods=28
    )
    sales = pd.DataFrame(
        [
            (d, s, i, int(rng.poisson(2)))
            for d in dates
            for s in STORES
            for i in items["item_id"]
        ],
        columns=["date", "store_id", "item_id", "units"],
    )
    calendar = pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "wm_yr_wk": 11545 + np.arange(28) // 7}
    )
    prices = pd.DataFrame(
        [
            (s, i, w, 3.0)
            for s in STORES
            for i in items["item_id"]
            for w in calendar["wm_yr_wk"].unique()
        ],
        columns=["store_id", "item_id", "wm_yr_wk", "sell_price"],
    )
    return sales, items, prices, calendar


def test_same_seed_gives_identical_tables(inputs):
    first = generate.generate(*inputs)
    second = generate.generate(*inputs)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_different_seed_changes_random_parts(inputs):
    base = generate.generate(*inputs)
    other = generate.generate(*inputs, seed=generate.SEED + 1)
    assert not base["initial_inventory"].equals(other["initial_inventory"])


def test_every_product_has_at_least_one_supplier(inputs):
    tables = generate.generate(*inputs)
    offered = set(tables["supplier_items"]["item_id"])
    assert offered == set(tables["products"]["item_id"])


def test_moq_is_a_whole_number_of_case_packs(inputs):
    offers = generate.generate(*inputs)["supplier_items"]
    assert (offers["moq_units"] % offers["case_pack"] == 0).all()


def test_store_stock_never_exceeds_shelf_capacity(inputs):
    inv = generate.generate(*inputs)["initial_inventory"]
    stores = inv[inv["location_id"].isin(STORES)]
    assert (stores["on_hand_units"] <= stores["capacity_units"]).all()
    assert (stores["on_hand_units"] >= 0).all()


def test_warehouse_stock_fits_warehouse_capacity(inputs):
    tables = generate.generate(*inputs)
    inv = tables["initial_inventory"]
    capacity = tables["locations"].set_index("location_id")["capacity_units"]
    on_hand = (
        inv[inv["location_id"].str.startswith("WH")]
        .groupby("location_id")["on_hand_units"]
        .sum()
    )
    for warehouse, units in on_hand.items():
        assert units <= capacity[warehouse]


def test_every_store_is_served_by_one_warehouse(inputs):
    lanes = generate.generate(*inputs)["lanes"]
    replenishment = lanes[lanes["lane_type"] == "replenishment"]
    assert sorted(replenishment["to_location"]) == STORES
