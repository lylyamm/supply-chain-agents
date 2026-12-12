"""Offline tests for the data agent evaluation: golden set structure and the accuracy metric."""

import datetime as dt
from pathlib import Path

import pytest
import yaml

from evals.data_agent.metric import compare
from evals.data_agent.run_eval import score, summarize

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def golden():
    return yaml.safe_load(
        (REPO / "evals" / "data_agent" / "golden.yaml").read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def layer():
    return yaml.safe_load(
        (REPO / "distributeur" / "semantic" / "semantic_layer.yaml").read_text(
            encoding="utf-8"
        )
    )


@pytest.fixture(scope="module")
def examples():
    return yaml.safe_load(
        (REPO / "distributeur" / "semantic" / "examples.yaml").read_text(
            encoding="utf-8"
        )
    )["examples"]


# ---------------------------------------------------------------------------
# Golden set
# ---------------------------------------------------------------------------


def test_golden_has_31_questions_across_three_levels(golden):
    questions = golden["questions"]
    assert len(questions) == 31
    assert len({q["id"] for q in questions}) == 31
    levels = [q["difficulty"] for q in questions]
    assert {lvl: levels.count(lvl) for lvl in set(levels)} == {
        "easy": 7,
        "medium": 15,
        "hard": 9,
    }


def test_golden_targets_the_current_semantic_layer(golden, layer):
    assert golden["semantic_layer_version"] == layer["version"]


def test_every_golden_term_is_defined(golden, layer):
    """Definition of done of the semantic layer: every term used in the reference questions is defined."""
    for q in golden["questions"]:
        assert not set(q["terms"]) - set(layer["glossary"]), q["id"]


def test_refusals_have_no_sql_and_others_are_select(golden):
    for q in golden["questions"]:
        if q.get("expected") == "refuse":
            assert q["sql"] is None, q["id"]
        else:
            assert q["sql"].lstrip().upper().startswith(("SELECT", "WITH")), q["id"]


def test_golden_does_not_reuse_few_shot_examples(golden, examples):
    """Evaluating on the examples the agent sees in its prompt would inflate the score."""
    seen_questions = {e["question"].strip().lower() for e in examples}
    seen_sql = {" ".join(e["sql"].split()) for e in examples if e["sql"]}
    for q in golden["questions"]:
        assert q["question"].strip().lower() not in seen_questions, q["id"]
        if q["sql"]:
            assert " ".join(q["sql"].split()) not in seen_sql, q["id"]


# ---------------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------------


def test_same_result_with_other_column_names_and_order():
    ref = [{"store_id": "CA_1", "units": 10}, {"store_id": "CA_2", "units": 20}]
    pred = [{"u": 20, "store": "CA_2"}, {"u": 10, "store": "CA_1"}]
    assert compare(ref, pred)[0]


def test_extra_predicted_columns_are_allowed():
    ref = [{"item_id": "A"}, {"item_id": "B"}]
    pred = [{"item_id": "B", "revenue": 5.0}, {"item_id": "A", "revenue": 9.0}]
    assert compare(ref, pred)[0]


def test_numbers_are_rounded_and_types_unified():
    ref = [{"x": 14.0, "y": 2809.944122}]
    pred = [{"x": 14, "y": 2809.94}]
    assert compare(ref, pred)[0]
    assert compare([{"r": 703281.71}], [{"r": 703282}], decimals=0)[0]


def test_dates_compare_as_iso_strings():
    assert compare([{"d": dt.date(2016, 1, 2)}], [{"d": "2016-01-02"}])[0]


def test_wrong_values_or_row_counts_fail():
    ref = [{"store_id": "CA_1", "units": 10}, {"store_id": "CA_2", "units": 20}]
    assert not compare(ref, [{"store_id": "CA_1", "units": 10}])[0]
    assert not compare(ref, [{"s": "CA_1", "u": 11}, {"s": "CA_2", "u": 20}])[0]


def test_rows_must_line_up_not_only_columns():
    ref = [{"s": "CA_1", "u": 10}, {"s": "CA_2", "u": 20}]
    pred = [{"s": "CA_1", "u": 20}, {"s": "CA_2", "u": 10}]
    match, reason = compare(ref, pred)
    assert not match and "line up" in reason


def test_order_matters_when_asked():
    ref = [{"x": 1}, {"x": 2}]
    assert compare(ref, [{"x": 2}, {"x": 1}])[0]
    assert not compare(ref, [{"x": 2}, {"x": 1}], order_matters=True)[0]


def test_two_reference_columns_cannot_share_one_predicted_column():
    ref = [{"a": 1, "b": 1}]
    assert not compare(ref, [{"a": 1}])[0]
    assert compare(ref, [{"a": 1, "c": 1}])[0]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def outcome(*results):
    return {"tool_results": list(results), "final_text": "answer"}


def test_score_uses_the_last_successful_query():
    q = {"id": "q", "difficulty": "easy", "question": "?", "sql": "SELECT 1"}
    first = {"status": "ok", "rows": [{"n": 3}], "sql_executed": "A"}
    second = {"status": "ok", "rows": [{"n": 4}], "sql_executed": "B"}
    record = score(q, outcome(first, second), reference=[{"n": 4}])
    assert record["correct"] and record["agent_sql"] == "B"


def test_score_refusals():
    q = {
        "id": "q",
        "difficulty": "hard",
        "question": "?",
        "sql": None,
        "expected": "refuse",
    }
    assert score(q, outcome(), None)["correct"]
    assert score(q, outcome({"status": "refused"}), None)["correct"]
    assert not score(q, outcome({"status": "ok", "rows": []}), None)["correct"]


def test_summary_by_level():
    records = [
        {"difficulty": "easy", "correct": True},
        {"difficulty": "easy", "correct": False},
        {"difficulty": "hard", "correct": True},
    ]
    summary = summarize(records)
    assert summary["overall"] == {"correct": 2, "correct_lenient": 2, "total": 3}
    assert summary["easy"] == {"correct": 1, "correct_lenient": 1, "total": 2}
    assert "medium" not in summary


def test_lenient_mode_accepts_extra_rows_containing_the_answer():
    ref = [{"supplier_id": "SUP_RELIABLE"}]
    pred = [
        {"supplier_id": "SUP_RELIABLE", "on_time_rate": 0.98},
        {"supplier_id": "SUP_LIMITED", "on_time_rate": 0.9},
    ]
    assert not compare(ref, pred)[0]
    assert compare(ref, pred, allow_extra_rows=True)[0]


def test_lenient_mode_still_needs_the_answer():
    ref = [{"stores": 4}]
    pred = [{"store_id": "CA_1"}, {"store_id": "CA_2"}]
    assert not compare(ref, pred, allow_extra_rows=True)[0]
    ref = [{"s": "CA_1", "u": 10}]
    assert not compare(
        ref, [{"s": "CA_1", "u": 11}, {"s": "CA_2", "u": 10}], allow_extra_rows=True
    )[0]


def test_score_records_strict_and_lenient():
    q = {"id": "q", "difficulty": "easy", "question": "?", "sql": "SELECT 1"}
    rows = [{"n": 68, "store": "TOTAL"}, {"n": 11, "store": "CA_1"}]
    record = score(q, outcome({"status": "ok", "rows": rows}), reference=[{"n": 68}])
    assert not record["correct"] and record["correct_lenient"]


def test_only_server_and_quota_errors_are_transient():
    from types import SimpleNamespace

    from evals.data_agent.run_eval import is_transient

    assert is_transient(SimpleNamespace(code=503))
    assert is_transient(SimpleNamespace(code=429))
    assert not is_transient(SimpleNamespace(code=400))
    assert not is_transient(ValueError("bad"))


def test_sql_fingerprint_ignores_layout_and_enforced_limit():
    from evals.data_agent.compare_runs import fingerprint

    a = "SELECT x\nFROM `p.d.t`\nLIMIT 100"
    b = "select x from p.d.t"
    assert fingerprint(a) == fingerprint(b)
    assert fingerprint("SELECT y FROM p.d.t") != fingerprint(b)


def test_reading_only_the_clock_still_counts_as_a_refusal():
    from evals.data_agent.run_eval import score

    question = {
        "id": "q",
        "difficulty": "medium",
        "question": "?",
        "expected": "refuse",
    }

    def outcome(sql):
        return {
            "tool_results": [{"status": "ok", "sql_executed": sql, "rows": []}],
            "final_text": "",
        }

    clock = "SELECT today FROM `sca-retail-lilia.live.clock`"
    sales = (
        "SELECT SUM(units) FROM `sca-retail-lilia.live.sales` WHERE date > '2016-03-01'"
    )
    assert score(question, outcome(clock), None)["correct"]
    assert not score(question, outcome(sales), None)["correct"]
