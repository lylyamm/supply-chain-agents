"""ADK tool exposed to the LLM, with a per-question budget for self-correction."""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext

from .executor import SqlRunner

BUDGET_KEY = "temp:data_agent_budget"


class CorrectionBudget:
    """Counts failed queries per question (ADK invocation).

    The first failure gives the agent `max_corrections` more tries. When they are used up, or
    after a final refusal, every further call is refused without touching BigQuery.
    """

    def __init__(self, state, invocation_id: str, max_corrections: int):
        self.state = state
        self.max_corrections = max_corrections
        budget = state.get(BUDGET_KEY) or {}
        if budget.get("invocation_id") != invocation_id:
            budget = {"invocation_id": invocation_id, "failures": 0, "closed": False}
        self.budget = dict(budget)

    @property
    def exhausted(self) -> bool:
        return self.budget["closed"] or self.budget["failures"] > self.max_corrections

    @property
    def corrections_left(self) -> int:
        return max(0, self.max_corrections + 1 - self.budget["failures"])

    def record(self, result: dict[str, Any]) -> None:
        if result["status"] != "ok":
            self.budget["failures"] += 1
            if not result.get("retryable", False):
                self.budget["closed"] = True
        self.state[BUDGET_KEY] = self.budget


def run_guarded_sql(
    runner: SqlRunner, sql: str, state, invocation_id: str
) -> dict[str, Any]:
    """Pure function behind the tool, testable without ADK or an LLM."""
    budget = CorrectionBudget(state, invocation_id, runner.settings.max_corrections)
    if budget.exhausted:
        return {
            "status": "refused",
            "reason": "retry_budget_exhausted",
            "message": "No more attempts for this question. Tell the user the query could "
            "not be answered and show the last error.",
            "retryable": False,
            "sql_submitted": sql,
        }
    result = runner.run(sql)
    budget.record(result)
    if result["status"] != "ok":
        result["corrections_left"] = 0 if budget.exhausted else budget.corrections_left
    return result


def make_run_sql_tool(runner: SqlRunner):
    def run_sql(sql: str, tool_context: ToolContext) -> dict:
        """Run one read-only BigQuery Standard SQL query and return its rows.

        Args:
            sql: A single SELECT statement using fully qualified table names such as
                `sca-retail-lilia.live.sales`.

        Returns:
            A dict with `status` ("ok", "refused" or "error"), `sql_executed` (the SQL actually
            run, with the enforced LIMIT), `rows`, and on failure `message`, `retryable` and
            `corrections_left`.
        """
        return run_guarded_sql(
            runner, sql, tool_context.state, tool_context.invocation_id
        )

    return run_sql
