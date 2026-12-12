"""Offline tests of the forecasting protocol, baselines and metrics (no Google Cloud call)."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from distributeur.forecast.baselines import (
    METHODS,
    backtest_errors,
    forecast,
    moving_average,
    seasonal_naive,
)
from distributeur.forecast.metrics import bias, coverage, score, wape
from distributeur.forecast.protocol import (
    FOLDS,
    HISTORY_END,
    MAX_HORIZON,
    DemandMatrix,
    Fold,
    check_folds,
)


def synthetic_matrix(n_series: int = 3, seed: int = 0) -> DemandMatrix:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2015-06-01", HISTORY_END, freq="D")
    rows = []
    for s in range(n_series):
        weekly = np.array([1, 1, 1, 1, 2, 4, 3]) * (s + 1)
        for i, d in enumerate(days):
            rows.append(
                {
                    "date": d.date(),
                    "store_id": "CA_1",
                    "item_id": f"FOODS_1_{s:03d}",
                    "dept_id": "FOODS_1",
                    "cat_id": "FOODS",
                    "units": int(weekly[d.day_of_week] + rng.poisson(1)),
                }
            )
    return DemandMatrix.from_long(pd.DataFrame(rows))


def test_folds_are_ordered_and_test_is_last():
    check_folds()
    assert FOLDS[-1].role == "test"
    assert FOLDS[-1].origin == dt.date(2015, 12, 4)
    assert FOLDS[-1].first_day == dt.date(2015, 12, 5)
    assert FOLDS[-1].last_day == dt.date(2016, 1, 1) == HISTORY_END


def test_overlapping_folds_are_rejected():
    bad = (
        Fold("a", "validation", dt.date(2016, 4, 10)),
        Fold("test", "test", dt.date(2016, 4, 24)),
    )
    with pytest.raises(ValueError):
        check_folds(bad)


def test_history_stops_at_origin_and_actuals_follow():
    m = synthetic_matrix()
    fold = FOLDS[-1]
    history, actual = m.history(fold), m.actuals(fold)
    assert m.days[history.shape[1] - 1].date() == fold.origin
    assert actual.shape == (3, MAX_HORIZON)
    start = m.day_index(fold.first_day)
    np.testing.assert_array_equal(actual, m.units[:, start : start + MAX_HORIZON])


def test_days_before_first_sale_are_zero():
    sales = pd.DataFrame(
        [
            {
                "date": dt.date(2015, 12, 20),
                "store_id": "CA_1",
                "item_id": "X",
                "dept_id": "D",
                "cat_id": "C",
                "units": 5,
            }
        ]
    )
    m = DemandMatrix.from_long(sales)
    assert m.units.sum() == 5
    assert m.units[0, m.day_index(dt.date(2015, 12, 19))] == 0


def test_seasonal_naive_repeats_last_week():
    history = np.arange(14, dtype=float).reshape(1, 14)
    out = seasonal_naive(history, 10)
    np.testing.assert_array_equal(out[0], [7, 8, 9, 10, 11, 12, 13, 7, 8, 9])


def test_moving_average_is_flat_mean_of_last_28_days():
    history = np.concatenate([np.full(10, 100.0), np.full(28, 2.0)]).reshape(1, -1)
    np.testing.assert_array_equal(moving_average(history, 5), np.full((1, 5), 2.0))


def test_intervals_contain_point_and_are_not_negative():
    m = synthetic_matrix()
    for method in METHODS.values():
        fc = forecast(method, m.history(FOLDS[-1]))
        assert (fc.lower <= fc.point).all() and (fc.point <= fc.upper).all()
        assert (fc.lower >= 0).all()


def test_backtest_uses_only_history():
    history = np.ones((2, 400))
    errors = backtest_errors(moving_average, history)
    assert errors.shape == (2, 6 * MAX_HORIZON)
    assert np.allclose(errors, 0)


def test_metrics_on_known_values():
    actual = np.array([[10.0, 0.0, 10.0]])
    point = np.array([[8.0, 2.0, 10.0]])
    assert wape(actual, point) == pytest.approx(4 / 20)
    assert bias(actual, point) == pytest.approx(0.0)
    assert coverage(actual, point - 1, point + 1) == pytest.approx(1 / 3)
    s = score(actual, point, point - 3, point + 3, horizon=2)
    assert s["wape"] == pytest.approx(4 / 10)
    assert s["coverage"] == 1.0


def test_evaluate_scores_every_fold_method_and_horizon():
    from evals.forecast.run_baselines import evaluate

    rows, forecasts = evaluate(synthetic_matrix())
    combos = {
        (r["fold"], r["method"], r["horizon"]) for r in rows if r["group"] == "all"
    }
    assert len(combos) == len(FOLDS) * len(METHODS) * 2
    assert len(forecasts) == len(FOLDS) * len(METHODS) * 3 * MAX_HORIZON
    test_rows = forecasts[forecasts["fold"] == "test"]
    assert test_rows["date"].min() == dt.date(2015, 12, 5)
    assert test_rows["date"].max() == dt.date(2016, 1, 1)
