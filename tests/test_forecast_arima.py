"""Offline tests of the ARIMA_PLUS SQL and of the alignment of its forecasts."""

import datetime as dt

import numpy as np
import pandas as pd

from distributeur.forecast import arima
from distributeur.forecast.protocol import FOLDS, MAX_HORIZON, DemandMatrix


def test_training_sql_stops_at_the_origin_and_writes_only_to_forecast():
    fold = FOLDS[-1]
    sql = arima.create_model_sql(fold)
    assert "WHERE date <= DATE '2015-12-04'" in sql
    assert "`sca-retail-lilia.live.sales`" in sql
    assert "`sca-retail-lilia.forecast.arima_item_store_test`" in sql
    assert "time_series_id_col = ['store_id', 'item_id']" in sql
    assert f"horizon = {MAX_HORIZON}" in sql


def test_forecast_sql_asks_for_a_90_percent_interval_and_clips_at_zero():
    sql = arima.forecast_sql(FOLDS[0])
    assert "0.9 AS confidence_level" in sql
    assert "GREATEST(prediction_interval_lower_bound, 0)" in sql


def test_byte_cap_is_below_one_euro_even_at_the_ml_rate():
    four_models_tib = 4 * arima.MAX_BYTES_BILLED / 1024**4
    assert four_models_tib * 312.5 < 1.0


def test_align_follows_matrix_order_and_fills_missing_series():
    sales = pd.DataFrame(
        [
            {
                "date": dt.date(2016, 4, 1),
                "store_id": s,
                "item_id": i,
                "dept_id": "D",
                "cat_id": "C",
                "units": 1,
            }
            for s, i in [("CA_1", "A"), ("CA_2", "B")]
        ]
    )
    matrix = DemandMatrix.from_long(sales)
    fold = FOLDS[-1]
    dates = [fold.first_day + dt.timedelta(days=d) for d in range(MAX_HORIZON)]
    frame = pd.DataFrame(
        {
            "store_id": "CA_2",
            "item_id": "B",
            "date": dates,
            "forecast": 2.0,
            "lower": 1.0,
            "upper": 3.0,
        }
    )
    point, lower, upper = arima.align(frame, matrix, fold)
    assert point.shape == (2, MAX_HORIZON)
    np.testing.assert_array_equal(point[0], 0.0)  # CA_1/A had no forecast
    np.testing.assert_array_equal(point[1], 2.0)
    assert (lower <= point).all() and (point <= upper).all()
