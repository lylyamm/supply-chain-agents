"""Offline tests of the live replay: clock moves, weekly cycle, refresh and monitoring rules."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from distributeur.forecast import monitoring, refresh
from distributeur.forecast.protocol import MAX_HORIZON
from simulation import replay


def test_cycle_runs_daily_by_default():
    cut = replay.CUTOFF
    assert len(replay.cycle_days(cut, cut + dt.timedelta(days=5))) == 5


def test_weekly_cycle_runs_every_seven_days_from_the_cutoff():
    cut = replay.CUTOFF
    assert replay.cycle_days(cut, cut + dt.timedelta(days=20), every=7) == [
        cut + dt.timedelta(days=7),
        cut + dt.timedelta(days=14),
    ]
    # Advancing day by day hits the same cycle days.
    assert replay.cycle_days(
        cut + dt.timedelta(days=6), cut + dt.timedelta(days=7), every=7
    ) == [cut + dt.timedelta(days=7)]
    assert replay.cycle_days(cut, cut + dt.timedelta(days=6), every=7) == []


def test_advance_reveals_only_the_new_days_and_moves_the_clock():
    sql = "\n".join(replay.advance_sql(dt.date(2016, 1, 1), dt.date(2016, 1, 8)))
    assert "date > DATE '2016-01-01' AND date <= DATE '2016-01-08'" in sql
    assert "SET today = DATE '2016-01-08'" in sql
    assert "DELETE" not in sql.upper()


def test_reset_rebuilds_live_up_to_the_cutoff_only():
    sql = "\n".join(replay.reset_sql(replay.CUTOFF))
    assert "date <= DATE '2016-01-01'" in sql
    for table in ("sales", "prices", "calendar", "clock", "ingestion_log"):
        assert f"live.{table}`" in sql


def test_refresh_frames_start_the_day_after_and_keep_checked_horizons():
    series = pd.DataFrame(
        {
            "item_id": ["A", "A"],
            "location_id": ["CA_1", "WH_NORTH"],
            "location_type": ["store", "warehouse"],
        }
    )
    point = np.tile(np.arange(1, MAX_HORIZON + 1, dtype=float), (2, 1))
    day = dt.date(2016, 1, 8)
    production, history = refresh.forecast_frames(
        series, point, point * 0.5, point * 2, day, 0.99
    )
    assert len(production) == 2 * MAX_HORIZON
    assert (production["period_start"] == dt.date(2016, 1, 9)).all()
    assert production["period_end"].max() == day + dt.timedelta(days=MAX_HORIZON)
    assert (production["trained_through"] == day).all()
    assert set(history["horizon_days"]) == set(refresh.CHECKED_HORIZONS)
    assert (history["issued_on"] == day).all()


def frame(actual, point, lower, upper):
    n = len(actual)
    return pd.DataFrame(
        {
            "actual_units": actual,
            "forecast_units": point,
            "lower_units": lower,
            "upper_units": upper,
            "location_type": ["store"] * n,
            "cat_id": ["FOODS"] * n,
        }
    )


def test_summary_metrics_match_the_protocol_definitions():
    rows = monitoring.summarize(frame([10, 0, 10], [8, 2, 10], [7, 1, 9], [9, 3, 11]))
    overall = rows[0]
    assert overall["group"] == "all" and overall["series"] == 3
    assert overall["wape"] == pytest.approx(4 / 20)
    assert overall["bias"] == pytest.approx(0)
    assert overall["coverage"] == pytest.approx(1 / 3)
    assert {r["group"] for r in rows} == {"all", "store", "FOODS"}


def test_alert_rules():
    ok = {"coverage": 0.9, "bias": 0.05, "wape": 0.30}
    assert monitoring.alerts_for(ok, 0.30) == []
    bad = {"coverage": 0.7, "bias": -0.2, "wape": 0.40}
    alerts = monitoring.alerts_for(bad, 0.30)
    assert len(alerts) == 3
    assert (
        monitoring.alerts_for({"coverage": 0.9, "bias": None, "wape": None}, None) == []
    )


def test_freshness_alerts():
    day = dt.date(2016, 1, 8)
    assert monitoring.freshness_alerts(day, 1200, day) == []
    assert len(monitoring.freshness_alerts(dt.date(2016, 1, 7), 0, day)) == 2
