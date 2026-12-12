# Data agent evaluation notes

How to run: `uv run python -m evals.data_agent.run_eval` (about 10 to 30 minutes depending on Vertex AI latency).
After a model outage, `--rerun-crashed evals/data_agent/results/<run>.json` reruns only the crashed questions and rewrites the merged report.

## Runs

| Date | Golden | Semantic layer | Model | Strict | Lenient | Notes |
|---|---|---|---|---|---|---|
| 2026-12-10 | v1 | v2 | gemini-3.8-flash | 25/30 | n/a | Baseline before the answer-format rule. Results not kept. |
| 2026-12-10 | v2 | v2 | gemini-3.8-flash | 30/30 | 30/30 | After the answer-format rule. 1 question rerun after a Vertex AI 503. |
| 2026-12-10 | v2 | v2 | gemini-3.8-flash | 30/30 | 30/30 | Pass 2. |
| 2026-12-10 | v2 | v2 | gemini-3.8-flash | 30/30 | 30/30 | Pass 3. |

## Stability over 3 passes

Compared with `uv run python -m evals.data_agent.compare_runs <run1.json> <run2.json> <run3.json>`
(report: `results/stability_20261210T120632.md`).

- Results: 30/30 correct in every pass.
- SQL: the same query in all 3 passes for only 9 of 27 questions. The agent rewrites the
  same logic differently (aliases, CTE or not, ORDER BY), so text equality is not a useful target.
- Cost: bytes scanned are identical across passes for every question at the MB scale. The
  agent scans as much as the reference, or less (it filtered Thanksgiving on date: 0.6 MB
  against 28.6 MB for the reference). One real gap: for "largest department" it used
  m5.sales (2.1 MB) twice out of three instead of sim.products (a few KB).
- Self-correction: h03 (5-table join with QUALIFY) fails on the first try in all 3 passes,
  then succeeds; h02 does the same in 2 of 3 passes. Several questions use 2 to 4 calls
  because the agent checks the data before answering: correct but slower.

## Typical failures (for the postmortem)

- **Answer format.** In the baseline, all 5 failures had a correct written answer but a query that returned more rows than asked: the full ranking instead of the top item (most reliable supplier, largest department, biggest growth), a per-store breakdown with a ROLLUP total instead of one total, the list of stores instead of their count. Fixed by a query rule: the result must match the format the question asks for.
- **Model outages.** Vertex AI returned 503 UNAVAILABLE during a run. They are now retried (15, 45, 90 s) and never scored as agent errors.
- **Guardrail recoveries.** Asked for all sales without a filter, the agent hit the 50 MB cap, then rewrote the query on the default 28-day window and said the result was truncated.

## Limits of the score

- Three passes so far, all 30/30; the SQL text varies between passes even when the result does not.
- The answer-format rule was added after seeing the baseline failures, so the 30/30 is partly fitted to this set. New questions should be added before the next tuning round.
- The golden questions and the semantic layer were written together; questions phrased by real users will be harder.


## v3: live replay (2026-12-10)

The agent now queries `live` (sales up to the replay clock) instead of `m5`, which only the replay's account can read. Semantic layer, examples and golden set v3: questions with 2016 dates moved before the clock, and one new question on the future, which must be refused (31 questions). Scored with the clock at 2016-01-01.

| Run | Strict | Lenient | Change |
|---|---|---|---|
| [v3](results/20261210T174502_gemini-3.8-flash_v3.md) | 30/31 | 31/31 | relative periods computed from `live.clock` inside the query |
| [v3_today](results/20261210T175436_gemini-3.8-flash_v3_today.md) | **31/31** | 31/31 | today's date given in the instructions, literal dates in queries |

- **Why the change**: a filter on a value read from `live.clock` stops BigQuery from pruning partitions. "Last 28 days in CA_3" scanned 60 MB instead of 1.4 MB, above the agent's 50 MB guardrail, so such questions would have been refused. The instruction is now rebuilt at each question with today's date read from `live.clock`.
- **Metric fix**: in the first v3 run, the future question read only `live.clock` and then refused, which the metric counted as an answer. Checking today before refusing is right, so a query that reads only the clock no longer counts as an answer; that run was rescored (noted in its report).
- The first run's other miss is the known format error on "which department has the most products" (the whole ranking in the last query). It passed in the second run.
