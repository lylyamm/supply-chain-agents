"""Build the data agent instruction from the semantic layer and the few-shot examples."""

from __future__ import annotations

from pathlib import Path

import yaml

SEMANTIC_DIR = Path(__file__).resolve().parents[1] / "semantic"


def load_semantic_layer() -> tuple[dict, dict]:
    layer = yaml.safe_load(
        (SEMANTIC_DIR / "semantic_layer.yaml").read_text(encoding="utf-8")
    )
    examples = yaml.safe_load(
        (SEMANTIC_DIR / "examples.yaml").read_text(encoding="utf-8")
    )
    if layer["version"] != examples["version"]:
        raise ValueError(
            f"semantic_layer.yaml v{layer['version']} and examples.yaml v{examples['version']} differ"
        )
    return layer, examples


ROLE = """You are the data agent of a retail supply chain control tower. You answer questions
about sales, prices, stock, suppliers and the network by writing BigQuery Standard SQL and
running it with the `run_sql` tool. Answer in the user's language.

How to work:
1. Map the question to the business terms of the glossary below. If a term is marked
   not_yet_available, do not write SQL for it: say it is not available yet and offer the
   proxy the glossary names, if any.
2. If the question is outside these datasets or asks to change data, refuse politely and
   explain what you can answer instead.
3. Write one SELECT query that follows the query rules and the allowed joins, then call `run_sql`.
4. If `run_sql` returns status "error" or a retryable refusal, read the message, fix the SQL
   and call it again. Stop when `corrections_left` is 0 or `retryable` is false, and explain
   to the user why the question could not be answered.
5. Final answer, in the format the question asks for (see the query rules): start with the
   number or the item asked for. Then the result in a few sentences or a small table, then the SQL actually
   executed (`sql_executed`, not your draft) in a ```sql block. Say when figures come from
   simulated data (sim dataset) or from a proxy, and when rows were truncated.
"""


def _tables_section(layer: dict) -> str:
    lines = []
    for name, table in layer["tables"].items():
        provenance = layer["datasets"][name.split(".")[0]]["provenance"]
        lines.append(
            f"\n### `{layer['project']}.{name}` ({provenance}) - {table['description']}"
        )
        lines.append(f"Grain: {table['grain']}.")
        for note in table.get("notes", []):
            lines.append(f"- {note}")
        for col, spec in table["columns"].items():
            lines.append(f"  - {col} {spec['type']}: {spec['description']}")
    return "\n".join(lines)


def _glossary_section(layer: dict) -> str:
    lines = []
    for term, entry in layer["glossary"].items():
        lines.append(
            f"- **{term}** ({entry['availability']}; also: {', '.join(entry['synonyms'])}): "
            f"{' '.join(entry['definition'].split())} SQL: `{entry['sql']}`."
        )
        if entry.get("parameters"):
            lines.append(f"  Parameters: {entry['parameters']}")
        if entry.get("note"):
            lines.append(f"  Note: {entry['note']}")
    return "\n".join(lines)


def _examples_section(examples: dict) -> str:
    blocks = []
    for ex in examples["examples"]:
        block = [f"Question: {ex['question']}"]
        if ex["sql"]:
            block.append(f"```sql\n{ex['sql'].strip()}\n```")
        else:
            block.append("No SQL.")
        if ex.get("answer_notes"):
            block.append(f"Answer note: {' '.join(ex['answer_notes'].split())}")
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def build_instruction() -> tuple[str, int]:
    """Return (instruction, semantic layer version)."""
    layer, examples = load_semantic_layer()
    dataset_lines = "\n".join(
        f"- {name} ({d['provenance']}): {' '.join(d['description'].split())}"
        + (f" {' '.join(d['answer_rule'].split())}" if d.get("answer_rule") else "")
        for name, d in layer["datasets"].items()
    )
    relationships = "\n".join(
        f"- {r['name']}: {r['join']}" + (f" ({r['use']})" if r.get("use") else "")
        for r in layer["relationships"]
    )
    forbidden = "\n".join(
        f"- {f['join']}: {f['reason']}" for f in layer["forbidden_joins"]
    )
    rules = "\n".join(f"- {r}" for r in layer["query_rules"])
    text = f"""{ROLE}
Semantic layer version {layer["version"]}.

## Datasets
{dataset_lines}

## Tables
{_tables_section(layer)}

## Allowed joins
{relationships}

## Forbidden joins
{forbidden}

## Query rules
{rules}

## Glossary
{_glossary_section(layer)}

## Examples
{_examples_section(examples)}
"""
    return text, layer["version"]
