"""Offline tests of the served forecasts and of the forecast tool (fake BigQuery client)."""

import datetime as dt

import numpy as np
import pytest

from distributeur.forecast.production import (
    actual_totals,
    calibrate_level,
    moving_average_totals,
    total_errors,
    totals_with_interval,
)
from distributeur.forecast_agent.service import ForecastService, normalize

# --- served forecasts ------------------------------------------------------------------


def test_total_errors_match_a_direct_computation():
    rng = np.random.default_rng(0)
    history = rng.poisson(3, (2, 300)).astype(float)
    errors = total_errors(history)
    last = history.shape[1] - 1 - 28
    origins = list(range(max(28, last - 168 + 1), last + 1))
    for t in (origins[0], last):
        for h in (1, 7, 28):
            actual = history[1, t + 1 : t + 1 + h].sum()
            predicted = history[1, t - 27 : t + 1].mean() * h
            assert errors[1, origins.index(t), h - 1] == pytest.approx(
                actual - predicted
            )


def test_totals_grow_with_the_horizon_and_intervals_contain_them():
    history = np.random.default_rng(1).poisson(2, (5, 400)).astype(float)
    point, lower, upper = totals_with_interval(history, 0.9)
    assert np.allclose(point[:, 27], 28 * history[:, -28:].mean(axis=1))
    assert (lower <= point).all() and (point <= upper).all() and (lower >= 0).all()
    assert np.allclose(moving_average_totals(history), point)


def test_calibration_picks_the_smallest_level_reaching_the_target():
    rng = np.random.default_rng(2)
    data = []
    for _ in range(2):
        units = rng.poisson(3, (200, 400)).astype(float)
        data.append((units[:, :372], units[:, 372:400]))
    level, table = calibrate_level(data, grid=(0.5, 0.9, 0.99), target=0.85)
    assert table[0.5] < table[0.9] <= table[0.99]
    assert level == next(lv for lv in (0.5, 0.9, 0.99) if table[lv] >= 0.85)
    assert actual_totals(np.ones((1, 28)))[0, 6] == 7


# --- forecast tool ---------------------------------------------------------------------


class FakeJob:
    def __init__(self, rows):
        self.rows = rows

    def result(self):
        return self.rows


class FakeClient:
    def __init__(self):
        self.queries = []

    def query(self, sql, job_config=None):
        self.queries.append((sql, job_config))
        if "MAX(trained_through)" in sql:
            return FakeJob([{"today": dt.date(2016, 1, 1)}])
        if "SELECT DISTINCT" in sql:
            return FakeJob(
                [
                    {
                        "item_id": "FOODS_3_282",
                        "location_id": "CA_1",
                        "location_type": "store",
                    },
                    {
                        "item_id": "FOODS_3_282",
                        "location_id": "WH_NORTH",
                        "location_type": "warehouse",
                    },
                ]
            )
        params = {p.name: p.value for p in job_config.query_parameters}
        return FakeJob(
            [
                {
                    "item_id": params["item_id"],
                    "location_id": params["location_id"],
                    "location_type": "warehouse"
                    if params["location_id"].startswith("WH")
                    else "store",
                    "horizon_days": params["horizon_days"],
                    "period_start": dt.date(2016, 1, 2),
                    "period_end": dt.date(2016, 1, 1)
                    + dt.timedelta(days=params["horizon_days"]),
                    "forecast_units": 130.42,
                    "lower_units": 90.0,
                    "upper_units": 171.3,
                    "interval_level": 0.99,
                    "method": "moving_average_28d",
                    "trained_through": dt.date(2016, 1, 1),
                }
            ]
        )


def test_normalize_accepts_loose_codes():
    assert normalize(" foods 3 282 ") == "FOODS_3_282"
    assert normalize("wh-north") == "WH_NORTH"


def test_forecast_returns_the_stored_row_with_its_interval():
    client = FakeClient()
    out = ForecastService(client).forecast("foods_3_282", "ca 1", 7)
    assert out["status"] == "ok"
    assert out["forecast_units"] == 130.4
    assert (
        out["interval_low_units"] <= out["forecast_units"] <= out["interval_high_units"]
    )
    assert out["period_end"] == "2016-01-08"
    sql, config = client.queries[-1]
    assert (
        "@item_id" in sql and "FOODS_3_282" not in sql
    )  # parameterised, never formatted
    assert {p.value for p in config.query_parameters} == {"FOODS_3_282", "CA_1", 7}


def test_warehouse_forecast_says_the_network_is_simulated():
    out = ForecastService(FakeClient()).forecast("FOODS_3_282", "WH_NORTH", 28)
    assert any("simulated" in n for n in out["notes"])


@pytest.mark.parametrize(
    ("product", "location", "horizon", "expected"),
    [
        ("FOODS_3_283", "CA_1", 7, "Unknown product"),
        ("FOODS_3_282", "TX_1", 7, "Unknown location"),
        ("FOODS_3_282", "CA_1", 0, "horizon_days"),
        ("FOODS_3_282", "CA_1", 29, "horizon_days"),
        ("FOODS_3_282", "CA_1", 7.5, "horizon_days"),
    ],
)
def test_bad_arguments_are_refused_before_any_forecast_query(
    product, location, horizon, expected
):
    client = FakeClient()
    out = ForecastService(client).forecast(product, location, horizon)
    assert out["status"] == "error" and expected in out["message"]
    assert all(
        "production_forecasts" in sql and "@item_id" not in sql
        for sql, _ in client.queries
    )


def test_unknown_product_gets_suggestions():
    out = ForecastService(FakeClient()).forecast("FOODS_3_283", "CA_1", 7)
    assert out["did_you_mean"] == ["FOODS_3_282"]


def test_agent_has_one_tool_and_no_sql_tool():
    from distributeur.forecast_agent.agent import build_forecast_agent, instruction

    agent = build_forecast_agent(ForecastService(FakeClient()))
    assert [t.__name__ for t in agent.tools] == ["forecast"]
    text = agent.instruction(
        None
    )  # today comes from the served forecasts, not a constant
    assert 'Today" is 2016-01-01' in text and "from 2016-01-02" in text
    assert "Never estimate" in instruction(dt.date(2016, 2, 5))
