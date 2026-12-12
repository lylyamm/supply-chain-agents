"""Offline tests of the global LightGBM forecaster: features never look past their origin."""

import numpy as np
import pandas as pd
import pytest

from distributeur.forecast import gbm
from distributeur.forecast.production import gbm_totals, interval, warehouse_groups
from distributeur.forecast.protocol import MAX_HORIZON, DemandMatrix

pytest.importorskip("lightgbm")


def small_inputs(n_days: int = 500, seed: int = 0) -> gbm.Inputs:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2011-01-29", periods=n_days, freq="D")
    rows = []
    for store in ("CA_1", "CA_2"):
        for item in ("FOODS_1_001", "HOBBIES_1_002"):
            lam = 3 if item.startswith("FOODS") else 1
            rows += [
                {
                    "date": d.date(),
                    "store_id": store,
                    "item_id": item,
                    "dept_id": item[:-4],
                    "cat_id": item.split("_")[0],
                    "units": int(rng.poisson(lam * (2 if d.day_of_week >= 5 else 1))),
                }
                for d in days
            ]
    matrix = DemandMatrix.from_long(pd.DataFrame(rows), end=days[-1].date())
    cal_days = pd.date_range(days[0], periods=n_days + 60, freq="D")
    calendar = pd.DataFrame(
        {
            "date": cal_days,
            "wm_yr_wk": 11101 + np.arange(len(cal_days)) // 7,
            "event_name_1": None,
            "event_type_1": None,
            "event_name_2": None,
            "snap": cal_days.day <= 10,
        }
    )
    prices = pd.DataFrame(
        [
            {
                "store_id": s,
                "item_id": i,
                "wm_yr_wk": w,
                "sell_price": 2.0 + (w % 5) / 10,
            }
            for s in ("CA_1", "CA_2")
            for i in ("FOODS_1_001", "HOBBIES_1_002")
            for w in calendar["wm_yr_wk"].unique()
        ]
    )
    return gbm.Inputs.build(matrix, calendar, prices)


def test_features_do_not_change_when_the_future_changes():
    inputs = small_inputs()
    origin = 400
    before = gbm.features(inputs, origin)
    inputs.matrix.units = inputs.matrix.units.copy()
    inputs.matrix.units[:, origin + 1 :] = 999  # tamper with every day after the origin
    inputs.price[:, origin + 1 :] = 999
    after = gbm.features(inputs, origin)
    pd.testing.assert_frame_equal(before, after)
    assert len(before) == 4 * MAX_HORIZON


def test_training_targets_end_by_the_origin():
    inputs = small_inputs()
    gbm_origins = gbm.TRAIN_ORIGINS
    x, y = gbm.training_set(inputs, 450)
    assert len(x) == len(y) and len(y) % (4 * MAX_HORIZON) == 0
    n_origins = len(y) // (4 * MAX_HORIZON)
    assert n_origins <= gbm_origins


def test_totals_and_warehouse_sums():
    inputs = small_inputs()
    series, groups = warehouse_groups(
        inputs.matrix, {"CA_1": "WH_NORTH", "CA_2": "WH_NORTH"}
    )
    point, errors, _ = gbm_totals(inputs, 470, groups)
    assert point.shape == (6, MAX_HORIZON) and errors.shape[0] == 6
    assert (np.diff(point, axis=1) >= 0).all()  # totals grow with the horizon
    # Warehouse FOODS_1_001 = CA_1 + CA_2.
    wh = series.index[
        (series["location_type"] == "warehouse") & (series["item_id"] == "FOODS_1_001")
    ][0]
    stores = series.index[
        (series["location_type"] == "store") & (series["item_id"] == "FOODS_1_001")
    ]
    np.testing.assert_allclose(point[wh], point[stores].sum(axis=0))
    lower, upper = interval(point, errors, 0.9)
    assert (lower <= point).all() and (point <= upper).all() and (lower >= 0).all()


def test_suspected_stockouts_flag_long_zero_runs_after_regular_sales():
    row = np.concatenate([np.full(30, 2.0), np.zeros(8), np.full(10, 2.0), np.zeros(3)])
    quiet = np.concatenate([np.zeros(30), np.zeros(8), np.ones(13)])
    mask = gbm.suspected_stockouts(np.vstack([row, quiet]))
    assert mask[0, 30:38].all() and mask[0].sum() == 8  # the 3-day run is too short
    assert not mask[1].any()  # no regular sales before: not a stock-out
