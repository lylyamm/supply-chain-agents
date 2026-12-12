"""Offline consistency checks for the semantic layer and the few-shot examples (no GCP)."""

import re
from pathlib import Path

import pytest
import yaml

SEMANTIC_DIR = Path(__file__).resolve().parents[1] / "distributeur" / "semantic"
AVAILABILITY = {"observed", "simulated", "proxy", "not_yet_available"}
TABLE_REF = re.compile(r"`([\w-]+)\.(\w+)\.(\w+)`")


@pytest.fixture(scope="module")
def layer():
    return yaml.safe_load(
        (SEMANTIC_DIR / "semantic_layer.yaml").read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def examples_file():
    return yaml.safe_load((SEMANTIC_DIR / "examples.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def examples(examples_file):
    return examples_file["examples"]


def test_versions_match(layer, examples_file):
    assert isinstance(layer["version"], int) and layer["version"] >= 1
    assert examples_file["version"] == layer["version"]


def test_every_table_belongs_to_a_declared_dataset(layer):
    for table in layer["tables"]:
        assert table.split(".")[0] in layer["datasets"], table


def test_every_column_has_a_type_and_a_description(layer):
    for table_name, table in layer["tables"].items():
        assert table["columns"], table_name
        for name, col in table["columns"].items():
            assert col.get("type") and col.get("description"), f"{table_name}.{name}"


def test_relationships_only_use_declared_tables(layer):
    tables = set(layer["tables"])
    for rel in layer["relationships"]:
        refs = set(re.findall(r"\b(live|sim)\.(\w+)\.\w+", rel["join"]))
        assert refs, rel["name"]
        for dataset, table in refs:
            assert f"{dataset}.{table}" in tables, f"{rel['name']}: {dataset}.{table}"


def test_glossary_terms_are_complete(layer):
    tables = set(layer["tables"])
    for term, entry in layer["glossary"].items():
        assert entry.get("definition") and entry.get("synonyms"), term
        assert entry["availability"] in AVAILABILITY, term
        for table in entry["tables"]:
            assert table in tables, f"{term}: {table}"
        for rel in entry.get("joins", []):
            assert rel in {r["name"] for r in layer["relationships"]}, f"{term}: {rel}"


def test_example_count_and_ids(examples):
    assert 15 <= len(examples) <= 21
    ids = [ex["id"] for ex in examples]
    assert len(ids) == len(set(ids))


def test_every_term_used_in_examples_is_defined(layer, examples):
    """Definition of done: each business term used in the questions is defined."""
    for ex in examples:
        assert ex["terms"], ex["id"]
        missing = set(ex["terms"]) - set(layer["glossary"])
        assert not missing, f"{ex['id']}: undefined terms {missing}"


def test_example_sql_is_read_only_and_uses_declared_tables(layer, examples):
    tables = set(layer["tables"])
    for ex in examples:
        if ex["sql"] is None:
            assert ex.get("answer_notes"), (
                f"{ex['id']}: a refusal must explain what to answer"
            )
            continue
        sql = ex["sql"].strip()
        assert re.match(r"(?i)^(SELECT|WITH)\b", sql), ex["id"]
        assert not re.search(
            r"(?i)\b(INSERT|UPDATE|DELETE|MERGE|CREATE|DROP|ALTER|TRUNCATE)\b", sql
        ), ex["id"]
        refs = {(p, f"{d}.{t}") for p, d, t in TABLE_REF.findall(sql)}
        assert refs, f"{ex['id']}: tables must be fully qualified"
        for project, table in refs:
            assert project == layer["project"], ex["id"]
            assert table in tables, f"{ex['id']}: {table}"
        assert {t for _, t in refs} == set(ex["tables"]), (
            f"{ex['id']}: tables list out of date"
        )
