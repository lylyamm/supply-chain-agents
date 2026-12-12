"""NL2SQL data agent: answers questions on the live and sim datasets, behind deterministic guardrails."""

from __future__ import annotations

import datetime as dt
import logging

from google.adk.agents import LlmAgent

from .config import Settings
from .executor import SqlRunner
from .prompt import build_instruction
from .tools import make_run_sql_tool

logger = logging.getLogger(__name__)


def today_section(today: dt.date) -> str:
    first = today - dt.timedelta(days=27)
    return f"""
## Today
Today is {today} (live.clock.today): the last day of sales known so far. Days after it are the
future. Write dates as literals computed from today, never as a subquery on live.clock: BigQuery
prunes partitions only on literal dates. For example the last 28 days are '{first}' to '{today}'.
"""


def read_today(runner: SqlRunner) -> dt.date:
    sql = f"SELECT today FROM `{runner.settings.project}.live.clock`"
    return next(iter(runner.client.query(sql).result()))["today"]


def build_data_agent(settings: Settings | None = None, client=None) -> LlmAgent:
    settings = settings or Settings.from_env()
    instruction, version = build_instruction()
    runner = SqlRunner(client, settings, semantic_version=version)
    logger.info("data agent: model %s, semantic layer v%s", settings.model, version)
    return LlmAgent(
        name="data_agent",
        model=settings.model,
        description="Answers questions on sales, prices, stock, suppliers and the network "
        "with read-only SQL on BigQuery, and returns the SQL it ran.",
        # A callable instruction is used as is: ADK does not substitute {placeholders} in it,
        # so braces in the SQL examples are safe. Rebuilt on each turn: the clock moves.
        instruction=lambda _ctx: instruction + today_section(read_today(runner)),
        tools=[make_run_sql_tool(runner)],
    )
