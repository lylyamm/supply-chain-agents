"""Unit tests for the data agent guardrails. No LLM and no GCP: BigQuery is faked."""

from types import SimpleNamespace

import pytest
from google.api_core import exceptions as gexc

from distributeur.data_agent.config import Settings
from distributeur.data_agent.executor import SqlRunner
from distributeur.data_agent.guardrails import (
    DryRunInfo,
    GuardrailError,
    check_dry_run,
    check_static,
    enforce_limit,
)
from distributeur.data_agent.prompt import build_instruction
from distributeur.data_agent.tools import run_guarded_sql

SETTINGS = Settings(max_bytes_scanned=50_000_000, row_limit=100, max_corrections=2)
SALES = ("sca-retail-lilia", "live", "sales")


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "  select units from `sca-retail-lilia.live.sales` where date = '2016-01-01';  ",
        "WITH t AS (SELECT 1 AS x) SELECT x FROM t",
        "(SELECT 1) UNION ALL (SELECT 2)",
        "SELECT 'please delete; drop table x' AS note",  # keywords inside a string are fine
        "SELECT 1 -- DROP TABLE x\n",
        "SELECT event_name_1 FROM `sca-retail-lilia.live.calendar` /* UPDATE */",
        "SELECT updated_at, offset_days FROM t",  # identifiers containing keywords
    ],
)
def test_static_accepts_read_only_queries(sql):
    check_static(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "-- only a comment",
        "DELETE FROM `sca-retail-lilia.live.sales` WHERE TRUE",
        "UPDATE `sca-retail-lilia.sim.products` SET case_pack = 1 WHERE TRUE",
        "INSERT INTO t VALUES (1)",
        "DROP TABLE `sca-retail-lilia.live.sales`",
        "CREATE TABLE x AS SELECT 1",
        "SELECT 1; DROP TABLE x",
        "SELECT 1; SELECT 2",
        "MERGE t USING s ON TRUE WHEN MATCHED THEN DELETE",
        "EXPORT DATA OPTIONS(uri='gs://x/*') AS SELECT 1",
        "DECLARE x INT64; SELECT x",
        "EXECUTE IMMEDIATE 'SELECT 1'",
        "SELECT * FROM `region-eu`.INFORMATION_SCHEMA.JOBS",
        "WITH t AS (SELECT 1) DELETE FROM x WHERE TRUE",
    ],
)
def test_static_refuses_everything_else(sql):
    with pytest.raises(GuardrailError) as err:
        check_static(sql)
    assert err.value.kind == "out_of_scope"
    assert not err.value.retryable


# ---------------------------------------------------------------------------
# LIMIT
# ---------------------------------------------------------------------------


def test_limit_is_appended_when_missing():
    assert enforce_limit("SELECT 1", 100).endswith("\nLIMIT 100")


def test_limit_is_lowered_when_too_high():
    assert enforce_limit("SELECT x FROM t ORDER BY x LIMIT 5000", 100) == (
        "SELECT x FROM t ORDER BY x LIMIT 100"
    )


def test_smaller_limit_is_kept():
    assert enforce_limit("SELECT x FROM t LIMIT 10", 100) == "SELECT x FROM t LIMIT 10"


def test_limit_inside_subquery_does_not_count():
    sql = "SELECT * FROM (SELECT x FROM t LIMIT 5000)"
    assert enforce_limit(sql, 100).endswith(")\nLIMIT 100")


def test_limit_in_trailing_comment_or_string_is_ignored():
    assert enforce_limit("SELECT 'LIMIT 5'", 100).endswith("\nLIMIT 100")
    assert enforce_limit("SELECT 1 -- LIMIT 5", 100) == "SELECT 1\nLIMIT 100"


# ---------------------------------------------------------------------------
# Dry-run checks
# ---------------------------------------------------------------------------


def test_dry_run_accepts_allowed_tables_under_the_cap():
    check_dry_run(DryRunInfo("SELECT", [SALES], 10 * 1024**2), SETTINGS)


@pytest.mark.parametrize(
    "table",
    [
        ("sca-retail-lilia", "secret", "salaries"),
        ("bigquery-public-data", "m5", "sales"),
        (
            "sca-retail-lilia",
            "m5",
            "sales",
        ),  # the replay's future: only replay-rw reads it
    ],
)
def test_dry_run_refuses_tables_outside_the_allowlist(table):
    with pytest.raises(GuardrailError) as err:
        check_dry_run(DryRunInfo("SELECT", [SALES, table], 1), SETTINGS)
    assert err.value.kind == "out_of_scope"


def test_dry_run_refuses_non_select_statements():
    with pytest.raises(GuardrailError) as err:
        check_dry_run(DryRunInfo("SCRIPT", [], 0), SETTINGS)
    assert err.value.kind == "out_of_scope"


def test_dry_run_refuses_queries_above_the_byte_cap():
    with pytest.raises(GuardrailError) as err:
        check_dry_run(DryRunInfo("SELECT", [SALES], 51_000_000), SETTINGS)
    assert err.value.kind == "too_expensive"
    assert err.value.retryable


# ---------------------------------------------------------------------------
# Runner and correction budget, with a fake BigQuery client
# ---------------------------------------------------------------------------


class FakeClient:
    """Mimics bigquery.Client.query for dry-runs and executions."""

    def __init__(
        self, tables=(SALES,), bytes_processed=1_000_000, rows=None, error=None
    ):
        self.tables = [
            SimpleNamespace(project=p, dataset_id=d, table_id=t) for p, d, t in tables
        ]
        self.bytes_processed = bytes_processed
        self.rows = rows if rows is not None else [{"store_id": "CA_1", "units": 3}]
        self.error = error
        self.executed: list[str] = []
        self.dry_runs: list[str] = []

    def query(self, sql, job_config=None):
        if job_config is not None and job_config.dry_run:
            self.dry_runs.append(sql)
            if self.error:
                raise self.error
            return SimpleNamespace(
                statement_type="SELECT",
                referenced_tables=self.tables,
                total_bytes_processed=self.bytes_processed,
            )
        self.executed.append(sql)
        assert job_config.maximum_bytes_billed == SETTINGS.max_bytes_scanned
        return SimpleNamespace(result=lambda max_results=None: self.rows[:max_results])


def test_runner_returns_rows_and_the_sql_executed():
    client = FakeClient()
    result = SqlRunner(client, SETTINGS, semantic_version=1).run(
        "SELECT store_id, units FROM t;"
    )
    assert result["status"] == "ok"
    assert result["sql_executed"] == "SELECT store_id, units FROM t\nLIMIT 100"
    assert result["rows"] == [{"store_id": "CA_1", "units": 3}]
    assert result["semantic_layer_version"] == 1
    assert client.executed == [result["sql_executed"]]


def test_runner_never_executes_a_refused_query():
    client = FakeClient(bytes_processed=500 * 1024**2)
    result = SqlRunner(client, SETTINGS).run("SELECT a FROM t")
    assert result["status"] == "refused" and result["reason"] == "too_expensive"
    assert client.executed == []

    client = FakeClient()
    result = SqlRunner(client, SETTINGS).run("DELETE FROM t WHERE TRUE")
    assert result["status"] == "refused" and result["reason"] == "out_of_scope"
    assert client.dry_runs == [] and client.executed == []


def test_runner_reports_sql_errors_as_retryable():
    client = FakeClient(error=gexc.BadRequest("Unrecognized name: unitz"))
    result = SqlRunner(client, SETTINGS).run("SELECT unitz FROM t")
    assert result["status"] == "error" and result["retryable"]
    assert "unitz" in result["message"]
    assert client.executed == []


def test_runner_reports_credential_failures_as_final():
    from google.auth.exceptions import RefreshError

    client = FakeClient(
        error=RefreshError("Unable to acquire impersonated credentials")
    )
    result = SqlRunner(client, SETTINGS).run("SELECT 1")
    assert result["status"] == "refused" and result["reason"] == "credentials"
    assert not result["retryable"]


def test_correction_budget_allows_two_corrections_then_stops():
    client = FakeClient(error=gexc.BadRequest("Syntax error"))
    runner = SqlRunner(client, SETTINGS)
    state = {}
    first = run_guarded_sql(runner, "SELECT bad", state, "q1")
    second = run_guarded_sql(runner, "SELECT bad", state, "q1")
    third = run_guarded_sql(runner, "SELECT bad", state, "q1")
    fourth = run_guarded_sql(runner, "SELECT bad", state, "q1")
    assert [r["corrections_left"] for r in (first, second, third)] == [2, 1, 0]
    assert fourth["reason"] == "retry_budget_exhausted"
    assert len(client.dry_runs) == 3  # the fourth call never reached BigQuery

    # A new question gets a fresh budget.
    assert run_guarded_sql(runner, "SELECT bad", state, "q2")["corrections_left"] == 2


def test_out_of_scope_refusal_closes_the_budget():
    runner = SqlRunner(FakeClient(), SETTINGS)
    state = {}
    refused = run_guarded_sql(runner, "DROP TABLE x", state, "q1")
    assert refused["corrections_left"] == 0
    after = run_guarded_sql(runner, "SELECT 1", state, "q1")
    assert after["reason"] == "retry_budget_exhausted"


def test_successful_queries_do_not_use_the_budget():
    runner = SqlRunner(FakeClient(), SETTINGS)
    state = {}
    for _ in range(5):
        assert run_guarded_sql(runner, "SELECT 1", state, "q1")["status"] == "ok"


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


def test_instruction_contains_the_semantic_layer():
    text, version = build_instruction()
    assert version >= 1
    assert f"Semantic layer version {version}" in text
    for needle in (
        "`sca-retail-lilia.live.sales`",
        "stock_coverage",
        "not_yet_available",
        "```sql",
    ):
        assert needle in text


# ---------------------------------------------------------------------------
# SELECT *
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM `sca-retail-lilia.live.sales`",
        "select distinct * from t",
        "SELECT * EXCEPT (d) FROM `sca-retail-lilia.live.calendar`",
        "SELECT s.* FROM `sca-retail-lilia.live.sales` AS s",
        "SELECT a, * FROM t",
        "SELECT `sca-retail-lilia.live.sales`.* FROM `sca-retail-lilia.live.sales`",
        "WITH t AS (SELECT * FROM x) SELECT a FROM t",
    ],
)
def test_select_star_is_refused_but_correctable(sql):
    with pytest.raises(GuardrailError) as err:
        check_static(sql)
    assert err.value.kind == "select_star"
    assert err.value.retryable


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) AS n FROM t",
        "SELECT a, b * c AS d FROM t",
        "SELECT SUM(s.units * p.sell_price) FROM t",
        "SELECT a,b*c FROM t",
        "SELECT '*' AS star",
    ],
)
def test_star_in_count_or_arithmetic_is_fine(sql):
    check_static(sql)


def test_every_example_and_golden_sql_passes_the_static_checks():
    from pathlib import Path

    import yaml

    repo = Path(__file__).resolve().parents[1]
    files = [
        (repo / "distributeur" / "semantic" / "examples.yaml", "examples"),
        (repo / "evals" / "data_agent" / "golden.yaml", "questions"),
    ]
    for path, key in files:
        for item in yaml.safe_load(path.read_text(encoding="utf-8"))[key]:
            if item["sql"]:
                check_static(item["sql"])


def test_today_section_gives_literal_dates():
    import datetime as dt

    from distributeur.data_agent.agent import today_section

    text = today_section(dt.date(2016, 1, 1))
    assert "Today is 2016-01-01" in text and "'2015-12-05' to '2016-01-01'" in text
