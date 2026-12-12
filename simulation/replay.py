"""Replay the M5 history as if it arrived live.

The agents only see the `live` dataset. It holds the sales and prices up to a simulated
"today" (`live.clock`); `m5` holds the rest, the future, and only this job may read it
(service account replay-rw). Advancing the clock reveals the next days, and on each cycle day
(every day by default) the forecasts issued 7 and 28 days earlier are checked against what
happened, then the model is retrained and the forecasts are republished.

Usage:
    uv run simulation/replay.py --reset              # today = 2016-01-01, the cutoff
    uv run simulation/replay.py --advance 7          # reveal one more week, cycle every day
    uv run simulation/replay.py --advance 28 --every 7    # cycle once a week only
    uv run simulation/replay.py --advance 28 --no-cycle   # reveal days only
    uv run simulation/replay.py --status

Run "live", one day per real day: schedule `--advance 1` daily (Cloud Scheduler + Cloud Run job).
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PROJECT = "sca-retail-lilia"
LOCATION = "EU"
CUTOFF = dt.date(2016, 1, 1)  # history the agents start with ends here
SOURCE_END = dt.date(2016, 5, 22)  # last day of M5
# Cycle (monitoring, retraining, republishing) every day after the cutoff: retraining takes
# about a minute, and daily refreshes are the retail norm. --every 7 gives a weekly cycle.
CYCLE_DAYS = 1
DEFAULT_SERVICE_ACCOUNT = f"replay-rw@{PROJECT}.iam.gserviceaccount.com"

M5 = f"`{PROJECT}.m5"
LIVE = f"`{PROJECT}.live"


def reset_sql(cutoff: dt.date) -> list[str]:
    d = f"DATE '{cutoff.isoformat()}'"
    return [
        f"""CREATE OR REPLACE TABLE {LIVE}.sales`
PARTITION BY DATE_TRUNC(date, MONTH) CLUSTER BY store_id, item_id
OPTIONS (description = 'Daily units per store and item, up to live.clock. Revealed by simulation/replay.py.')
AS SELECT date, store_id, item_id, dept_id, cat_id, units
FROM {M5}.sales` WHERE date <= {d}""",
        # The calendar (weeks, events, SNAP days) is known in advance, so it is copied whole.
        f"""CREATE OR REPLACE TABLE {LIVE}.calendar`
OPTIONS (description = 'Walmart calendar: weeks, events and SNAP days, known in advance.')
AS SELECT date, d, wm_yr_wk, weekday, wday, month, year, event_name_1, event_type_1,
          event_name_2, event_type_2, snap
FROM {M5}.calendar`""",
        # Shelf prices are set per week: the current week's prices are known, later ones are not.
        f"""CREATE OR REPLACE TABLE {LIVE}.prices`
CLUSTER BY store_id, item_id
OPTIONS (description = 'Weekly shelf prices, up to the week of live.clock.')
AS SELECT store_id, item_id, wm_yr_wk, sell_price
FROM {M5}.prices`
WHERE wm_yr_wk <= (SELECT wm_yr_wk FROM {M5}.calendar` WHERE date = {d})""",
        f"""CREATE OR REPLACE TABLE {LIVE}.clock`
OPTIONS (description = 'The replay clock: one row, today = the last day of sales revealed.')
AS SELECT {d} AS today, CURRENT_TIMESTAMP() AS updated_at""",
        f"""CREATE OR REPLACE TABLE {LIVE}.ingestion_log`
OPTIONS (description = 'One row per day revealed by the replay: rows added and when.')
AS SELECT date, COUNT(*) AS sales_rows, CURRENT_TIMESTAMP() AS ingested_at, 'reset' AS event
FROM {M5}.sales` WHERE date = {d} GROUP BY date""",
    ]


def advance_sql(today: dt.date, new_today: dt.date) -> list[str]:
    old, new = f"DATE '{today.isoformat()}'", f"DATE '{new_today.isoformat()}'"
    return [
        f"""INSERT INTO {LIVE}.sales` (date, store_id, item_id, dept_id, cat_id, units)
SELECT date, store_id, item_id, dept_id, cat_id, units
FROM {M5}.sales` WHERE date > {old} AND date <= {new}""",
        f"""INSERT INTO {LIVE}.prices` (store_id, item_id, wm_yr_wk, sell_price)
SELECT store_id, item_id, wm_yr_wk, sell_price
FROM {M5}.prices`
WHERE wm_yr_wk > (SELECT wm_yr_wk FROM {M5}.calendar` WHERE date = {old})
  AND wm_yr_wk <= (SELECT wm_yr_wk FROM {M5}.calendar` WHERE date = {new})""",
        f"""INSERT INTO {LIVE}.ingestion_log` (date, sales_rows, ingested_at, event)
SELECT date, COUNT(*), CURRENT_TIMESTAMP(), 'advance'
FROM {M5}.sales` WHERE date > {old} AND date <= {new} GROUP BY date""",
        f"""UPDATE {LIVE}.clock` SET today = {new}, updated_at = CURRENT_TIMESTAMP() WHERE TRUE""",
    ]


def cycle_days(
    today: dt.date,
    new_today: dt.date,
    cutoff: dt.date = CUTOFF,
    every: int = CYCLE_DAYS,
) -> list[dt.date]:
    """Days in (today, new_today] on which the cycle runs: cutoff + every * k."""
    return [
        today + dt.timedelta(days=i)
        for i in range(1, (new_today - today).days + 1)
        if ((today + dt.timedelta(days=i)) - cutoff).days % every == 0
    ]


def make_client():
    import google.auth
    from google.auth import impersonated_credentials
    from google.cloud import bigquery

    account = os.environ.get("REPLAY_SERVICE_ACCOUNT", DEFAULT_SERVICE_ACCOUNT)
    credentials = None
    if account:
        source, _ = google.auth.default()
        credentials = impersonated_credentials.Credentials(
            source_credentials=source,
            target_principal=account,
            target_scopes=["https://www.googleapis.com/auth/bigquery"],
        )
    return bigquery.Client(project=PROJECT, location=LOCATION, credentials=credentials)


def run_all(client, statements: list[str]) -> None:
    from google.cloud import bigquery

    config = bigquery.QueryJobConfig(labels={"agent": "replay"})
    for sql in statements:
        client.query(sql, job_config=config).result()


def today(client) -> dt.date:
    return next(iter(client.query(f"SELECT today FROM {LIVE}.clock`").result()))[
        "today"
    ]


def cycle(day: dt.date) -> None:
    """Check the forecasts due on `day`, then retrain and republish, as forecast-rw."""
    from distributeur.forecast import monitoring, refresh
    from distributeur.forecast.bq import make_client as forecast_client

    client = forecast_client()
    report = monitoring.check(client, day)
    refresh.refresh(client, day)
    print(f"  cycle {day}: {report}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--reset", action="store_true", help=f"Back to the cutoff ({CUTOFF})"
    )
    group.add_argument(
        "--advance", type=int, metavar="DAYS", help="Reveal this many days"
    )
    group.add_argument("--status", action="store_true")
    parser.add_argument(
        "--no-cycle", action="store_true", help="Do not refresh or check forecasts"
    )
    parser.add_argument(
        "--every",
        type=int,
        default=CYCLE_DAYS,
        metavar="DAYS",
        help=f"Days between cycles (default {CYCLE_DAYS}: daily)",
    )
    args = parser.parse_args()

    client = make_client()
    if args.reset:
        run_all(client, reset_sql(CUTOFF))
        print(f"Reset: today = {CUTOFF}")
        if not args.no_cycle:
            from distributeur.forecast import refresh
            from distributeur.forecast.bq import make_client as forecast_client

            refresh.refresh(forecast_client(), CUTOFF, reset_history=True)
            print(f"  forecasts issued on {CUTOFF}")
        return
    current = today(client)
    if args.status:
        print(f"Today = {current}; {(SOURCE_END - current).days} days of future left.")
        return
    if args.advance < 1:
        sys.exit("--advance needs at least 1 day.")
    target = min(current + dt.timedelta(days=args.advance), SOURCE_END)
    if target == current:
        sys.exit(f"Nothing left to reveal: today is already {SOURCE_END}.")
    # Reveal up to each cycle day, run the cycle there, then go on: the cycle never sees
    # a day after the one it runs on.
    stops = [] if args.no_cycle else cycle_days(current, target, every=args.every)
    for stop in sorted({*stops, target}):  # target can also be a cycle day: run it once
        if stop > current:
            run_all(client, advance_sql(current, stop))
            print(f"Revealed {current + dt.timedelta(days=1)} to {stop}")
            current = stop
        if stop in stops:
            cycle(stop)
    print(f"Today = {current}")


if __name__ == "__main__":
    main()
