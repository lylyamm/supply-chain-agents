"""forecast(product, location, horizon): the only way the agent gets a number.

It validates the arguments in code, reads one row of `forecast.production_forecasts` with a
parameterised query (no SQL is written by the LLM), and returns the forecast with its interval.
"""

from __future__ import annotations

import datetime as dt
import difflib
import re
from dataclasses import dataclass, field

from distributeur.forecast.bq import DATASET
from distributeur.forecast.protocol import MAX_HORIZON

TABLE = f"{DATASET}.production_forecasts"

CATALOG_SQL = f"""
SELECT DISTINCT item_id, location_id, location_type
FROM `{TABLE}`
"""

TODAY_SQL = f"SELECT MAX(trained_through) AS today FROM `{TABLE}`"

FORECAST_SQL = f"""
SELECT item_id, location_id, location_type, horizon_days, period_start, period_end,
       forecast_units, lower_units, upper_units, interval_level, method, trained_through
FROM `{TABLE}`
WHERE item_id = @item_id AND location_id = @location_id AND horizon_days = @horizon_days
"""


METHODS = {
    "lightgbm_global": "one gradient-boosting model (LightGBM) for all products, from recent "
    "sales, weekday, events, SNAP days and price, retrained every day",
    "moving_average_28d": "mean of the last 28 days",
}


def normalize(code: str) -> str:
    """'foods 3 282' -> 'FOODS_3_282', 'ca-1' -> 'CA_1', 'wh north' -> 'WH_NORTH'."""
    return re.sub(r"[\s\-]+", "_", code.strip()).upper()


def error(message: str, **extra) -> dict:
    return {"status": "error", "message": message} | extra


@dataclass
class ForecastService:
    client: object
    _catalog: dict[str, set[str]] | None = field(default=None, repr=False)
    _location_types: dict[str, str] = field(default_factory=dict, repr=False)

    def catalog(self) -> dict[str, set[str]]:
        """Products and locations that have a forecast, read once."""
        if self._catalog is None:
            rows = list(self.client.query(CATALOG_SQL).result())
            self._catalog = {
                "products": {r["item_id"] for r in rows},
                "locations": {r["location_id"] for r in rows},
            }
            self._location_types = {r["location_id"]: r["location_type"] for r in rows}
        return self._catalog

    def today(self) -> dt.date:
        """Last day of sales the current forecasts were built on (moves with the replay)."""
        return next(iter(self.client.query(TODAY_SQL).result()))["today"]

    def forecast(self, product: str, location: str, horizon_days: int) -> dict:
        catalog = self.catalog()
        item, loc = normalize(product), normalize(location)
        if item not in catalog["products"]:
            close = difflib.get_close_matches(item, sorted(catalog["products"]), n=3)
            return error(f"Unknown product {product!r}.", did_you_mean=close)
        if loc not in catalog["locations"]:
            return error(
                f"Unknown location {location!r}.",
                known_locations=sorted(catalog["locations"]),
            )
        if not isinstance(horizon_days, int) or not 1 <= horizon_days <= MAX_HORIZON:
            today = self.today()
            first = today + dt.timedelta(days=1)
            last = today + dt.timedelta(days=MAX_HORIZON)
            return error(
                f"horizon_days must be a whole number from 1 to {MAX_HORIZON}: forecasts "
                f"cover {first} to {last}, the {MAX_HORIZON} days after the last day of history."
            )
        rows = list(
            self.client.query(
                FORECAST_SQL, job_config=_params(item, loc, horizon_days)
            ).result()
        )
        if not rows:
            return error("No forecast stored for this product and location.")
        r = rows[0]
        return {
            "status": "ok",
            "product": r["item_id"],
            "location": r["location_id"],
            "location_type": r["location_type"],
            "period_start": str(r["period_start"]),
            "period_end": str(r["period_end"]),
            "horizon_days": r["horizon_days"],
            "forecast_units": round(float(r["forecast_units"]), 1),
            "interval_low_units": round(float(r["lower_units"]), 1),
            "interval_high_units": round(float(r["upper_units"]), 1),
            "interval_coverage": "about 90% of real totals fell inside intervals built "
            "this way on the validation and test months",
            "method": METHODS.get(r["method"], r["method"]),
            "trained_through": str(r["trained_through"]),
            "notes": _notes(r["location_type"]),
        }


def _notes(location_type: str) -> list[str]:
    notes = ["Sales history is observed (Walmart M5)."]
    if location_type == "warehouse":
        notes.append(
            "Warehouse demand is the sum of the stores it serves; the store-to-warehouse "
            "network is simulated."
        )
    return notes


def _params(item: str, location: str, horizon: int):
    from google.cloud import bigquery

    return bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("item_id", "STRING", item),
            bigquery.ScalarQueryParameter("location_id", "STRING", location),
            bigquery.ScalarQueryParameter("horizon_days", "INT64", horizon),
        ],
        labels={"agent": "forecast_agent"},
    )
