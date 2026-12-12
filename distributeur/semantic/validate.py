"""Check the semantic layer and the few-shot examples against the live BigQuery datasets.

Usage:
    uv run distributeur/semantic/validate.py              # schema check, dry-run and run every example
    uv run distributeur/semantic/validate.py --dry-run    # schema check and dry-run only (no bytes billed)

Checks:
  1. Every table and column declared in semantic_layer.yaml exists in BigQuery with the same type,
     and no live column is missing from the YAML.
  2. Every example SQL is valid (dry-run) and scans less than MAX_BYTES.
  3. Without --dry-run, every example runs and returns at least one row.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).parent
MAX_BYTES = 200 * 1024**2  # 200 MiB: the whole live.sales table is about 100 MB


def load_yaml(name: str) -> dict:
    return yaml.safe_load((HERE / name).read_text(encoding="utf-8"))


def check_schema(client, layer: dict) -> list[str]:
    errors = []
    for table_name, table in layer["tables"].items():
        live = {
            f.name: f.field_type
            for f in client.get_table(f"{layer['project']}.{table_name}").schema
        }
        declared = {name: col["type"] for name, col in table["columns"].items()}
        for name, col_type in declared.items():
            if name not in live:
                errors.append(f"{table_name}.{name}: declared but not in BigQuery")
            elif live[name] != col_type:
                errors.append(
                    f"{table_name}.{name}: declared {col_type}, BigQuery has {live[name]}"
                )
        for name in live.keys() - declared.keys():
            errors.append(f"{table_name}.{name}: in BigQuery but not described")
    return errors


def check_examples(client, examples: list[dict], run: bool) -> list[str]:
    from google.cloud import bigquery

    errors = []
    for ex in examples:
        if ex["sql"] is None:
            print(f"  {ex['id']:<40} no SQL (expected refusal)")
            continue
        try:
            dry = client.query(
                ex["sql"], job_config=bigquery.QueryJobConfig(dry_run=True)
            )
        except Exception as exc:  # noqa: BLE001 - report every failing example, not only the first
            errors.append(f"{ex['id']}: dry-run failed: {exc}")
            continue
        scanned = dry.total_bytes_processed
        if scanned > MAX_BYTES:
            errors.append(
                f"{ex['id']}: scans {scanned / 1e6:.1f} MB, limit {MAX_BYTES / 1e6:.0f} MB"
            )
            continue
        line = f"  {ex['id']:<40} {scanned / 1e6:7.2f} MB"
        if run:
            config = bigquery.QueryJobConfig(maximum_bytes_billed=MAX_BYTES)
            rows = list(client.query(ex["sql"], job_config=config).result())
            if not rows:
                errors.append(f"{ex['id']}: returned no rows")
            line += f"  {len(rows):>4} rows  first: {dict(rows[0]) if rows else None}"
        print(line)
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dry-run", action="store_true", help="Do not execute the example queries"
    )
    args = parser.parse_args()

    from google.cloud import bigquery

    layer = load_yaml("semantic_layer.yaml")
    examples_file = load_yaml("examples.yaml")
    examples = examples_file["examples"]
    print(
        f"Semantic layer version {layer['version']}, examples version {examples_file['version']}"
    )
    client = bigquery.Client(project=layer["project"], location=layer["location"])

    errors = check_schema(client, layer)
    print(f"Schema: {len(layer['tables'])} tables checked, {len(errors)} errors")
    errors += check_examples(client, examples, run=not args.dry_run)

    for err in errors:
        print(f"ERROR {err}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
