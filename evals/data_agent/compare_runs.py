"""Compare several evaluation runs: same answers? same SQL? same cost?

Usage:
    uv run python -m evals.data_agent.compare_runs evals/data_agent/results/A.json B.json C.json

For each question it reports:
  - correct: the strict result in each run;
  - SQL variants: how many different queries the agent wrote (whitespace, case, backticks
    and the enforced LIMIT are ignored);
  - bytes: bytes scanned by the agent's query in each run, and the ratio to the reference
    query (1.0 = as optimised as the reference; above 1 = scans more).
Bytes come from the run record, or from a free BigQuery dry-run of the stored SQL.
Writes a markdown report next to the first run.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

HERE = Path(__file__).parent


def fingerprint(sql: str | None) -> str | None:
    if sql is None:
        return None
    text = re.sub(r"\s+", " ", sql.replace("`", "")).strip().lower()
    return re.sub(r"\s*limit \d+$", "", text)


def dry_run_bytes(client, sql: str | None, cache: dict) -> int | None:
    if sql is None:
        return None
    if sql not in cache:
        from google.cloud import bigquery

        job = client.query(
            sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        )
        cache[sql] = job.total_bytes_processed
    return cache[sql]


def compare_runs(runs: list[dict], golden: dict, client) -> tuple[list[dict], dict]:
    cache: dict = {}
    by_id = [{r["id"]: r for r in run["records"]} for run in runs]
    rows = []
    for q in golden["questions"]:
        records = [ids.get(q["id"]) for ids in by_id]
        correct = [bool(r and r["correct"]) for r in records]
        sqls = [r.get("agent_sql") if r else None for r in records]
        variants = len({fingerprint(s) for s in sqls if s})
        agent_bytes = [
            (r.get("agent_bytes_processed") if r else None)
            or dry_run_bytes(client, s, cache)
            for r, s in zip(records, sqls)
        ]
        ref_bytes = dry_run_bytes(client, q["sql"], cache) if q["sql"] else None
        ratios = [
            round(b / ref_bytes, 2) if b is not None and ref_bytes else None
            for b in agent_bytes
        ]
        rows.append(
            {
                "id": q["id"],
                "difficulty": q["difficulty"],
                "correct": correct,
                "sql_variants": variants,
                "agent_bytes": agent_bytes,
                "reference_bytes": ref_bytes,
                "ratio_to_reference": ratios,
                "tool_calls": [r.get("tool_calls") if r else None for r in records],
            }
        )
    n = len(rows)
    with_sql = [r for r in rows if r["sql_variants"]]
    summary = {
        "runs": len(runs),
        "questions": n,
        "correct_per_run": [
            sum(r["correct"][i] for r in rows) for i in range(len(runs))
        ],
        "correct_in_all_runs": sum(all(r["correct"]) for r in rows),
        "same_sql_in_all_runs": sum(r["sql_variants"] == 1 for r in with_sql),
        "questions_with_sql": len(with_sql),
        "same_cost_in_all_runs": sum(
            len({b for b in r["agent_bytes"] if b is not None}) == 1 for r in with_sql
        ),
        "scans_more_than_reference": sum(
            any(x is not None and x > 1.05 for x in r["ratio_to_reference"])
            for r in rows
        ),
    }
    return rows, summary


def write_markdown(
    path: Path, names: list[str], rows: list[dict], summary: dict
) -> None:
    mb = lambda b: "-" if b is None else f"{b / 1e6:.1f}"
    lines = [
        f"# Stability across {summary['runs']} evaluation runs",
        "",
        "Runs: " + ", ".join(f"`{n}`" for n in names),
        "",
        f"- Correct per run: {summary['correct_per_run']} out of {summary['questions']}",
        f"- Correct in every run: {summary['correct_in_all_runs']}/{summary['questions']}",
        f"- Same SQL in every run: {summary['same_sql_in_all_runs']}/{summary['questions_with_sql']} questions with SQL",
        f"- Same bytes scanned in every run: {summary['same_cost_in_all_runs']}/{summary['questions_with_sql']}",
        f"- Questions where the agent scans more than the reference (>5%): {summary['scans_more_than_reference']}",
        "",
        "| Question | Level | Correct | SQL variants | Agent MB per run | Reference MB | Ratio to reference | Tool calls |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['id']}` | {r['difficulty']} | {' '.join('✓' if c else '✗' for c in r['correct'])} "
            f"| {r['sql_variants'] or '-'} | {' / '.join(mb(b) for b in r['agent_bytes'])} "
            f"| {mb(r['reference_bytes'])} | {' / '.join('-' if x is None else str(x) for x in r['ratio_to_reference'])} "
            f"| {' / '.join(str(t) for t in r['tool_calls'])} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "runs", nargs="+", type=Path, help="Result .json files to compare"
    )
    args = parser.parse_args()

    from google.cloud import bigquery

    runs = [json.loads(p.read_text(encoding="utf-8")) for p in args.runs]
    versions = {run["meta"]["golden_version"] for run in runs}
    if len(versions) != 1:
        raise SystemExit(f"Runs use different golden set versions: {versions}")
    golden = yaml.safe_load((HERE / "golden.yaml").read_text(encoding="utf-8"))
    if golden["version"] not in versions:
        raise SystemExit("The runs do not match the current golden.yaml version.")
    client = bigquery.Client(project="sca-retail-lilia", location="EU")
    rows, summary = compare_runs(runs, golden, client)
    out = args.runs[0].parent / f"stability_{args.runs[0].stem.split('_')[0]}.md"
    write_markdown(out, [p.stem for p in args.runs], rows, summary)
    print(json.dumps(summary, indent=2))
    print(f"Report: {out}")


if __name__ == "__main__":
    main()
