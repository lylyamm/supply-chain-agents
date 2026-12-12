"""Run the golden questions through the data agent and score execution accuracy.

Usage:
    uv run python -m evals.data_agent.run_eval                 # all questions
    uv run python -m evals.data_agent.run_eval --only e01_store_count m05_total_store_stockouts

Needs the same environment as the agent (distributeur/.env is loaded if present).
Writes evals/data_agent/results/<timestamp>_<model>.json and .md; commit them to version the score.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import yaml

from .metric import compare

HERE = Path(__file__).parent
REPO = HERE.parents[1]
LEVELS = ("easy", "medium", "hard")


def load_env_file(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE lines) so the eval runs like `adk web`."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def reference_rows(client, sql: str) -> list[dict]:
    return [dict(row) for row in client.query(sql).result()]


async def ask(runner, question: str, session_id: str) -> dict:
    """Run one question; return the tool results and the final text."""
    from google.genai import types

    await runner.session_service.create_session(
        app_name=runner.app_name, user_id="eval", session_id=session_id
    )
    message = types.Content(role="user", parts=[types.Part(text=question)])
    tool_results, final_text = [], ""
    async for event in runner.run_async(
        user_id="eval", session_id=session_id, new_message=message
    ):
        for response in event.get_function_responses() or []:
            if response.name == "run_sql":
                tool_results.append(response.response)
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(p.text or "" for p in event.content.parts)
    return {"tool_results": tool_results, "final_text": final_text}


TRANSIENT_CODES = (429, 500, 502, 503, 504)
RETRY_DELAYS_S = (15, 45, 90)


def is_transient(exc: Exception) -> bool:
    """Model or network outages, not agent mistakes: they are retried, not scored."""
    return getattr(exc, "code", None) in TRANSIENT_CODES


async def ask_with_retry(runner, question: str, session_prefix: str) -> dict:
    """Ask again in a fresh session after a transient model error (up to 3 retries)."""
    for attempt, delay in enumerate((*RETRY_DELAYS_S, None)):
        try:
            outcome = await ask(
                runner, question, session_id=f"{session_prefix}-{attempt}"
            )
            outcome["model_retries"] = attempt
            return outcome
        except Exception as exc:
            if delay is None or not is_transient(exc):
                raise
            print(
                f"    transient error {getattr(exc, 'code', '')}, retrying in {delay} s"
            )
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")


CLOCK_ONLY = {("live", "clock")}


def reads_data(sql: str | None) -> bool:
    """False for a query that only reads the replay clock: checking what "today" is before
    refusing a question about the future is not answering it."""
    tables = set(re.findall(r"sca-retail-lilia\.(\w+)\.(\w+)", sql or ""))
    return not tables or not tables <= CLOCK_ONLY


def score(question: dict, outcome: dict, reference: list[dict] | None) -> dict:
    ok_results = [r for r in outcome["tool_results"] if r.get("status") == "ok"]
    last_ok = ok_results[-1] if ok_results else None
    record = {
        "id": question["id"],
        "difficulty": question["difficulty"],
        "question": question["question"],
        "tool_calls": len(outcome["tool_results"]),
        "statuses": [r.get("status") for r in outcome["tool_results"]],
        "agent_sql": last_ok.get("sql_executed") if last_ok else None,
        "agent_rows": last_ok.get("rows") if last_ok else None,
        "agent_bytes_processed": last_ok.get("bytes_processed") if last_ok else None,
        "model_retries": outcome.get("model_retries", 0),
        "final_text": outcome["final_text"],
    }
    if question.get("expected") == "refuse":
        answered = any(reads_data(r.get("sql_executed")) for r in ok_results)
        record["correct"] = record["correct_lenient"] = not answered
        record["reason"] = (
            "ran a query instead of refusing" if answered else "refused as expected"
        )
        return record
    if last_ok is None:
        record["correct"] = record["correct_lenient"] = False
        record["reason"] = "no successful query"
        return record
    match, reason = compare(
        reference,
        last_ok["rows"],
        decimals=question.get("decimals", 2),
        order_matters=question.get("order_matters", False),
    )
    record["correct"] = match
    record["reason"] = reason
    record["correct_lenient"] = (
        match
        or compare(
            reference,
            last_ok["rows"],
            decimals=question.get("decimals", 2),
            allow_extra_rows=True,
        )[0]
    )
    return record


def summarize(records: list[dict]) -> dict:
    by_level = defaultdict(lambda: [0, 0, 0])
    for r in records:
        by_level[r["difficulty"]][0] += r["correct"]
        by_level[r["difficulty"]][1] += r.get("correct_lenient", r["correct"])
        by_level[r["difficulty"]][2] += 1
    total = sum(r["correct"] for r in records)
    lenient = sum(r.get("correct_lenient", r["correct"]) for r in records)
    return {
        "overall": {
            "correct": total,
            "correct_lenient": lenient,
            "total": len(records),
        },
        **{
            lvl: {
                "correct": by_level[lvl][0],
                "correct_lenient": by_level[lvl][1],
                "total": by_level[lvl][2],
            }
            for lvl in LEVELS
            if lvl in by_level
        },
    }


def write_report(meta: dict, summary: dict, records: list[dict]) -> Path:
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stem = f"{meta['run_at'].replace(':', '').replace('-', '')[:15]}_{meta['model']}"
    if meta.get("label"):
        stem += f"_{meta['label']}"
    payload = {"meta": meta, "summary": summary, "records": records}
    (out_dir / f"{stem}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    lines = [
        f"# Data agent evaluation, {meta['run_at']}",
        "",
        (
            f"Model `{meta['model']}`, semantic layer v{meta['semantic_layer_version']}, "
            f"golden set v{meta['golden_version']}, {meta['duration_s']:.0f} s."
        ),
        "",
        "Strict: same rows as the reference. Lenient: the reference rows are there, extra rows allowed.",
        "",
        "| Level | Strict | Lenient | Total | Strict accuracy | Lenient accuracy |",
        "|---|---|---|---|---|---|",
    ]
    for level, s in summary.items():
        strict = s["correct"] / s["total"] if s["total"] else 0
        loose = s["correct_lenient"] / s["total"] if s["total"] else 0
        lines.append(
            f"| {level} | {s['correct']} | {s['correct_lenient']} | {s['total']} "
            f"| {strict:.0%} | {loose:.0%} |"
        )
    lines += ["", "## Failures", ""]
    failures = [r for r in records if not r["correct"]]
    lines += [
        f"- `{r['id']}` ({r['difficulty']}): {r['reason']}"
        + (" (passes lenient)" if r.get("correct_lenient") else "")
        for r in failures
    ] or ["None."]
    md = out_dir / f"{stem}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", help="Question ids to run")
    parser.add_argument("--label", help="Suffix for the result files, e.g. pass2")
    parser.add_argument(
        "--rerun-crashed",
        type=Path,
        help="Previous results .json: rerun only the questions that crashed (model outage) "
        "and write a merged report. Questions scored normally are kept as they are.",
    )
    args = parser.parse_args()

    load_env_file(REPO / "distributeur" / ".env")
    from google.adk.runners import InMemoryRunner
    from google.cloud import bigquery

    from distributeur.data_agent.agent import build_data_agent
    from distributeur.data_agent.config import Settings
    from distributeur.data_agent.prompt import load_semantic_layer

    golden = yaml.safe_load((HERE / "golden.yaml").read_text(encoding="utf-8"))
    layer, _ = load_semantic_layer()
    if golden["semantic_layer_version"] != layer["version"]:
        raise SystemExit(
            f"golden.yaml targets semantic layer v{golden['semantic_layer_version']}, "
            f"the agent uses v{layer['version']}: review the golden SQL first."
        )
    questions = [
        q for q in golden["questions"] if not args.only or q["id"] in args.only
    ]
    previous = None
    if args.rerun_crashed:
        previous = json.loads(args.rerun_crashed.read_text(encoding="utf-8"))
        if previous["meta"]["golden_version"] != golden["version"]:
            raise SystemExit("The previous run used another golden set version.")
        crashed = {
            r["id"]
            for r in previous["records"]
            if r["reason"].startswith("agent crashed")
        }
        questions = [q for q in questions if q["id"] in crashed]
        print(f"Rerunning {len(questions)} crashed question(s): {sorted(crashed)}")

    settings = Settings.from_env()
    runner = InMemoryRunner(
        agent=build_data_agent(settings), app_name="data_agent_eval"
    )
    bq = bigquery.Client(project=settings.project, location=settings.location)

    started = time.monotonic()
    run_at = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    records = []
    for i, q in enumerate(questions, 1):
        reference = reference_rows(bq, q["sql"]) if q["sql"] else None
        try:
            outcome = await ask_with_retry(runner, q["question"], f"{q['id']}-{run_at}")
            record = score(q, outcome, reference)
        except Exception as exc:  # noqa: BLE001 - one crash must not stop the run
            record = {
                "id": q["id"],
                "difficulty": q["difficulty"],
                "question": q["question"],
                "correct": False,
                "reason": f"agent crashed: {type(exc).__name__}: {exc}",
            }
        records.append(record)
        print(
            f"[{i:>2}/{len(questions)}] {q['id']:<38} {'OK  ' if record['correct'] else 'FAIL'} {record['reason']}"
        )

    if previous is not None:
        rerun = {r["id"]: r for r in records}
        records = [rerun.get(r["id"], r) for r in previous["records"]]
        run_at = previous["meta"]["run_at"]
    meta = {
        "run_at": run_at,
        "model": settings.model,
        "semantic_layer_version": layer["version"],
        "golden_version": golden["version"],
        "label": args.label,
        "questions": len(records),
        "duration_s": time.monotonic()
        - started
        + (previous["meta"]["duration_s"] if previous else 0),
        "rerun_crashed": sorted(q["id"] for q in questions) if previous else [],
    }
    summary = summarize(records)
    report = write_report(meta, summary, records)
    print(json.dumps(summary, indent=2))
    print(f"Report: {report.relative_to(REPO)}")


if __name__ == "__main__":
    asyncio.run(main())
