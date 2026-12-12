"""Ask the data agent one or more questions from the command line (end-to-end, real LLM and BigQuery).

Usage:
    uv run python -m distributeur.data_agent.ask "How many units did each store sell in November 2015?"

Needs Vertex AI: GOOGLE_GENAI_USE_VERTEXAI=TRUE, GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION
(see distributeur/.env). Set DATA_AGENT_SERVICE_ACCOUNT to query BigQuery as the read-only
service account.
"""

from __future__ import annotations

import asyncio
import logging
import sys

from google.adk.runners import InMemoryRunner

from .agent import build_data_agent


async def main(questions: list[str]) -> None:
    runner = InMemoryRunner(agent=build_data_agent(), app_name="data_agent")
    for question in questions:
        print(f"\n=== {question}")
        # One session per question, so each question gets its own correction budget and context.
        await runner.run_debug(question, session_id=f"q{hash(question)}", verbose=True)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    asyncio.run(main(sys.argv[1:]))
