"""NL2SQL data agent: answers questions on the m5 and sim datasets, behind deterministic guardrails."""

from __future__ import annotations

import logging

from google.adk.agents import LlmAgent

from .config import Settings
from .executor import SqlRunner
from .prompt import build_instruction
from .tools import make_run_sql_tool

logger = logging.getLogger(__name__)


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
        # so braces in the SQL examples are safe.
        instruction=lambda _ctx: instruction,
        tools=[make_run_sql_tool(runner)],
    )
