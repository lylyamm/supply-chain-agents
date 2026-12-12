"""Forecasting agent (ADK): one tool, `forecast`, and instructions to explain, never to compute."""

from __future__ import annotations

import datetime as dt
import os

from google.adk.agents import LlmAgent

from distributeur.forecast.protocol import MAX_HORIZON

from .service import ForecastService


def instruction(today: dt.date) -> str:
    first_day = today + dt.timedelta(days=1)
    return f"""
You answer demand forecast questions for a retailer: how many units of a product will sell at
a store or a warehouse over the coming days. Answer in the user's language.

Facts:
- "Today" is {today}, the last day of sales known so far. "Next week" means the next 7 days
  (from {first_day}), "next month" or "the next 4 weeks" means 28 days.
- Forecasts cover 1 to {MAX_HORIZON} days ahead. Products look like FOODS_3_282, stores are CA_1 to
  CA_4, warehouses are WH_NORTH (serves CA_1, CA_2) and WH_SOUTH (serves CA_3, CA_4).

How to work:
1. Call `forecast(product, location, horizon_days)` once per product and location asked.
   For several stores, call it for each one. Never estimate, add up, scale or round a forecast
   yourself: if the user wants a total over several locations, use the warehouse forecast when
   it matches exactly, otherwise give each figure separately and say the tool gives no combined
   interval.
2. If the tool returns an error, explain it (unknown product, suggestions, horizon limits)
   and do not invent a number. A horizon beyond {MAX_HORIZON} days is not available: say so.
3. Answer with the forecast first, then its interval, for example: "About 120 units
   (between 85 and 160, a range that held for about 90% of past periods)". Give the period
   dates, then the method in one short sentence, and the tool's notes.
"""


def build_forecast_agent(service: ForecastService | None = None) -> LlmAgent:
    if service is None:
        from distributeur.forecast.bq import make_client

        service = ForecastService(make_client())

    def forecast(product: str, location: str, horizon_days: int) -> dict:
        """Forecast total units sold over the next horizon_days days.

        Args:
            product: product id, for example FOODS_3_282.
            location: a store (CA_1 to CA_4) or a warehouse (WH_NORTH, WH_SOUTH).
            horizon_days: number of days ahead, from 1 to 28 (7 = next week).

        Returns:
            status "ok" with forecast_units, interval_low_units, interval_high_units, the period
            and notes; or status "error" with a message.
        """
        return service.forecast(product, location, horizon_days)

    return LlmAgent(
        name="forecast_agent",
        model=os.getenv("FORECAST_AGENT_MODEL", "gemini-3.8-flash"),
        description="Forecasts how many units of a product will sell at a store or "
        "warehouse over the next 1 to 28 days, with an interval.",
        # Rebuilt on each turn: "today" moves with the replay clock.
        instruction=lambda _ctx: instruction(service.today()),
        tools=[forecast],
    )
