"""Ask the forecasting agent from the command line (end-to-end: real LLM and BigQuery).

Usage:
    uv run python -m distributeur.forecast_agent.ask "How many FOODS_3_282 will CA_1 sell next week?"

Reads distributeur/.env for the Vertex AI settings. BigQuery is read as forecast-rw.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_env(path: Path = ENV_FILE) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


async def main(questions: list[str]) -> None:
    from google.adk.runners import InMemoryRunner

    from .agent import build_forecast_agent

    runner = InMemoryRunner(agent=build_forecast_agent(), app_name="forecast_agent")
    for i, question in enumerate(questions):
        print(f"\n=== {question}")
        await runner.run_debug(question, session_id=f"q{i}", verbose=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    load_env()
    asyncio.run(main(sys.argv[1:]))
