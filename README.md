# supply-chain-agents

A supply chain control tower for a retailer, built as a team of AI agents on Google Cloud (Google ADK, BigQuery, Vertex AI, A2A). Each agent has one job (answering data questions, forecasting demand, proposing replenishment orders) and is evaluated with numbers before it is trusted.

- **Ask the data in plain language** and get an answer, the figure first, with the SQL that produced it. The agent queries real Walmart sales (M5) and a simulated supply chain (warehouses, suppliers, stock), never writes, and refuses what the data cannot answer.
- **Forecast demand** per product, store or warehouse over the next 1 to 28 days, with an interval that held for about 90% of past periods. The agent calls a forecast tool and never computes a number itself.
- **Propose replenishment orders** that trade off cost, lead time and stock-out risk, negotiated with supplier agents over A2A, and evaluated in a simulator (later phases).

**Status:** phases S2 and S3 done, running on a live replay: the agents see sales up to a clock that starts on 2016-01-01, and the 142 following days are revealed week by week, with forecast monitoring and retraining at each step (see [Live replay](#live-replay)). The data agent scores **31/31** on 31 reference questions, with the clock at 2016-01-01 (30/30 in each of 3 runs before the replay). The forecasting agent serves a 28-day moving average, which tied with BigQuery ML ARIMA_PLUS and beat a seasonal naive on the validation months (see [Results](#results)). Replenishment is next.

## What it does

**Data agent (NL2SQL)**

- **Understands the business words**: a semantic layer defines 31 terms (stock-out, coverage, lead time, lost margin, fill rate...) as SQL, with French and English synonyms, and says for each one whether it is observed, simulated, a proxy, or not available yet.
- **Writes one read-only query**, using only the joins the semantic layer allows. Three joins that silently inflate results (for example sales to prices without the week) are listed as forbidden, with the reason.
- **Answers in the format asked**: a question asking for a number gets a number, "which store" gets one store, "top 5" gets five rows. The answer starts with the figure, then a short explanation, then the SQL that actually ran.
- **Corrects itself**: when BigQuery returns an error, or a guardrail asks for a cheaper query, the agent reads the message and rewrites the query, at most twice per question.
- **Says where the numbers come from**: any figure from the simulated dataset is flagged as a simulated assumption, never presented as observed data.
- **Refuses instead of guessing**: write requests, other datasets, and questions the data cannot answer (stock on a past date, fill rate) get a clear refusal, with a proxy offered when one exists.

**Guardrails, in code and in IAM**

Safety does not depend on the model. Every query goes through checks written in plain Python and tested without the LLM:

| Check | What it blocks |
| --- | --- |
| Static check | anything but a single `SELECT` / `WITH`; write and admin keywords; `INFORMATION_SCHEMA`; `SELECT *` (the agent must list the columns it needs) |
| BigQuery dry run (free) | tables outside the `live` and `sim` datasets, resolved by BigQuery itself, so aliases and CTEs cannot hide a table; queries scanning more than 50 MB |
| Execution | a billing cap (`maximum_bytes_billed`), a 100-row limit, a label on every job for cost tracking |
| IAM | the agent runs as its own service account, `data-agent-ro`, with read access to the two datasets and the right to run jobs, nothing else. A write is refused by BigQuery even if every check above failed. No key file: the developer impersonates the account. |

**Forecasting agent**

- **One tool, no SQL**: `forecast(product, location, horizon_days)` checks its arguments in code (unknown product with suggestions, unknown location, horizon from 1 to 28 days) and reads one row of `forecast.production_forecasts` with a parameterised query.
- **The code calculates, the LLM explains**: the agent turns "next week" or "the next 4 weeks" into a horizon, calls the tool, and answers with the figure, its interval and the period. It is told never to add up, scale or round a forecast; beyond 28 days it says so and gives the longest forecast available.
- **Stores and warehouses**: a warehouse forecast is the forecast of the summed demand of the stores it serves, with its own interval, not the sum of store intervals.
- **Its own service account**, `forecast-rw`: reads `live` and `sim`, writes only to the `forecast` dataset. It cannot read `m5`, which holds the future of the replay (verified: refused by BigQuery).

## The data

BigQuery datasets in the EU region, kept apart so that simulated data can never be mistaken for observed data, and the future never leaks into what the agents see.

- **`m5`, observed**: real Walmart sales from the [M5 Forecasting](https://www.kaggle.com/competitions/m5-forecasting-accuracy) competition. A reproducible subset: the 4 California stores (CA_1 to CA_4), 300 products across 7 departments, daily from 2011-01-29 to 2016-05-22. Loaded by `data/load_m5.py`, which checks the archive's fingerprint (see [data/SOURCES.md](data/SOURCES.md) for the license). Only the replay's account reads it.
- **`live`, observed, as known today**: the same sales, prices and calendar, up to the replay clock (`live.clock`). This is what the agents query.
- **`sim`, simulated**: what M5 does not have and replenishment needs. 2 warehouses (WH_NORTH serves CA_1 and CA_2, WH_SOUTH serves CA_3 and CA_4), 3 suppliers with different profiles (cheap but slow, expensive but reliable, limited capacity), transport lanes, product costs, and the stock of every location on 2016-01-02. Generated by `simulation/generate.py` from a fixed seed and the real M5 demand.

```mermaid
erDiagram
    CALENDAR ||--o{ SALES : "date"
    SALES }o--|| PRICES : "store, item, week (via calendar)"
    CALENDAR ||--o{ PRICES : "wm_yr_wk"
    PRODUCTS ||--o{ SALES : "item_id"
    LOCATIONS ||--o{ SALES : "store_id = location_id"
    PRODUCTS ||--o{ INITIAL_INVENTORY : "item_id"
    LOCATIONS ||--o{ INITIAL_INVENTORY : "location_id"
    LOCATIONS ||--o{ LANES : "from / to location"
    SUPPLIERS ||--o{ SUPPLIER_ITEMS : "supplier_id"
    PRODUCTS ||--o{ SUPPLIER_ITEMS : "item_id"

    SALES {
        date date
        string store_id
        string item_id
        int units
    }
    CALENDAR {
        date date
        int wm_yr_wk
        string event_name_1
        bool snap
    }
    PRICES {
        string store_id
        string item_id
        int wm_yr_wk
        float sell_price
    }
    PRODUCTS {
        string item_id
        int case_pack
        float reference_unit_cost
        float stockout_cost_per_unit
    }
    LOCATIONS {
        string location_id
        string location_type
        string warehouse_id
        int capacity_units
    }
    LANES {
        string from_location
        string to_location
        int transit_days
        float cost_per_unit
    }
    SUPPLIERS {
        string supplier_id
        float lead_time_mean_days
        float on_time_rate
        int weekly_capacity_units
    }
    SUPPLIER_ITEMS {
        string supplier_id
        string item_id
        float unit_cost
        int moq_units
    }
    INITIAL_INVENTORY {
        string location_id
        string item_id
        int on_hand_units
        float avg_daily_demand
    }
```

`SALES`, `CALENDAR` and `PRICES` are in `live` (observed, up to the clock); the other tables are in `sim` (simulated). Only the main columns are shown: the full description of every column, grain and join is in [distributeur/semantic/semantic_layer.yaml](distributeur/semantic/semantic_layer.yaml).

## How it works

```mermaid
flowchart LR
    U[Question in French or English] --> A[Data agent<br/>Gemini on Vertex AI]
    S[(Semantic layer<br/>tables, joins, rules, 31 terms<br/>+ 20 validated examples)] --> A
    A -- SQL --> G{Guardrails<br/>static check, dry run}
    G -- refused, with the reason --> A
    G -- accepted --> B[(BigQuery<br/>live + sim, read-only account)]
    B -- rows or error --> A
    A --> R[Answer: figure first,<br/>explanation, SQL executed]
```

1. **Semantic layer** (`distributeur/semantic/`). The agent's instructions are built from a YAML file: datasets and their provenance, the 10 tables with their columns and grain, 13 allowed joins with their cardinality, 3 forbidden joins, query rules, and the glossary. 20 question-to-SQL examples show the house style; each one is run against BigQuery by `validate.py`. The layer has a version number, written in every evaluation result, so scores can be compared across versions.
2. **Agent** (`distributeur/data_agent/`). An ADK `LlmAgent` with a single tool, `run_sql`. The tool runs the guardrails, executes the query and returns the rows, or a refusal saying whether the agent may retry. A correction budget, kept per question, stops loops.
3. **"Today" moves**: at each question, the agent's instructions get today's date from `live.clock`, and relative periods ("recently", "last week") are written as literal dates from it. A first version computed them inside the query from `live.clock`: BigQuery could not prune partitions and scanned 60 MB instead of 1.4 MB. A question on a period after the clock gets "not known yet" and a pointer to the forecasting agent.
4. **Business terms that are not in the data**: M5 has no stock history and no orders. Rather than invent them, the glossary marks them: a *stock-out* is read from the simulated stock snapshot; a *suspected stock-out* in the sales history is 7 or more days without sales on a product that sold at least one unit a day before; the *fill rate* is not available until the simulator produces orders, and the agent says so.

## Results

### Data agent

31 reference questions written for this evaluation, none of them among the agent's examples: 7 easy, 15 medium, 9 hard, including 4 that must be refused (one asks for sales after the clock) and joins across both datasets (sales grouped by warehouse, a store's stock against its warehouse's, products offered by several suppliers).

**Measure: execution accuracy.** The agent's query is run and its rows are compared with those of a reference query: every reference column must be found, matched by value, with the same rows. Extra context columns are allowed, extra rows are not. The SQL text is not compared, since two different queries can both be right. A refusal question is right when no query ran.

| Level | v2, runs 1 to 3 (full history) | v3, live replay (clock at 2016-01-01) |
| --- | --- | --- |
| Easy | 7 / 7 | 7 / 7 |
| Medium | 14 / 14 | 15 / 15 |
| Hard | 9 / 9 | 9 / 9 |
| **Total** | **30 / 30** (each run) | **31 / 31** |

Model `gemini-3.8-flash` (Vertex AI, EU). v3 moved the questions with 2016 dates before the clock and added a question on the future, which the agent refuses without running a query. A first v3 run, with the clock read inside queries, scored 30/31 (details in [evals/data_agent/NOTES.md](evals/data_agent/NOTES.md)); the score above is the run with today's date given in the instructions.

**What changed the score**

| Change | Measured |
| --- | --- |
| Answer-format rule | First run: 25 / 30. All 5 failures had the right answer in the text but returned the whole ranking or breakdown instead of the one figure asked ("which department is largest", "how many stores"). A query rule now asks for the format of the question: 30 / 30. |
| Stability over 3 runs | Same result for every question in every run. The SQL text is identical in all 3 runs for only 9 of 27 questions (aliases, CTEs, ordering change), the bytes scanned are identical for every question. |
| Cost against the reference | The agent scans as much as the reference query or less (Thanksgiving question: 0.6 MB against 28.6 MB, it filtered on the date first). One gap: "largest department" read the sales table (2.1 MB) in 2 runs out of 3 instead of the products table (a few KB). |
| Self-correction | The hardest question (5 tables, cheapest supplier per out-of-stock product) fails on the first try in all 3 runs, reads BigQuery's error and succeeds on the second. |
| Model outages | Vertex AI returned "503 unavailable" during a run. These errors are retried and never scored as agent mistakes. |

<details>
<summary>An example answer (hard question, simulated data)</summary>

> For FOODS_3_282, how does each store's stock compare with the stock of the warehouse that serves it?

| Store | Warehouse | Store stock | Store coverage (days) | Warehouse stock | Warehouse coverage (days) |
| --- | --- | --- | --- | --- | --- |
| CA_1 | WH_NORTH | 209 | 11.2 | 360 | 11.8 |
| CA_2 | WH_NORTH | 97 | 8.2 | 360 | 11.8 |
| CA_3 | WH_SOUTH | 46 | 2.3 | 696 | 25.4 |
| CA_4 | WH_SOUTH | 81 | 10.5 | 696 | 25.4 |

CA_3 is under the 3-day threshold, but its warehouse holds about 25 days of stock. *All figures are simulated (sim dataset, snapshot of 2016-01-02).* The agent then shows the SQL it ran: the inventory table joined to itself through the warehouse of each store.

</details>

**Limits.** The format rule was added after seeing the first run's failures, so 30/30 is partly fitted to this set: new questions should come before the next round of tuning. The questions were written by the same person as the semantic layer; questions from real users will be harder. Details and typical failures: [evals/data_agent/NOTES.md](evals/data_agent/NOTES.md).

### Forecasting

**Protocol.** 1,200 daily series (store x product), history up to the replay cutoff (2016-01-01). The model sees every day up to an origin and is scored on the next 28 days, never the reverse. Three validation periods of 28 days (from 2015-09-12 to 2015-12-04) are used to choose; the last 28 days before the cutoff (2015-12-05 to 2016-01-01) are the test, reported once. Horizons of 7 and 28 days. Metrics: WAPE (sum of absolute errors / sum of sales, defined despite the 57% of days without a sale), bias, and the coverage of a 90% interval.

| WAPE at 28 days, daily forecasts | Validation (mean of 3 months) | Test month |
| --- | --- | --- |
| Seasonal naive (last week repeated) | 92.7% | 103.5% |
| **Moving average, 28 days** | **77.2%** | 86.7% |
| BigQuery ML ARIMA_PLUS, one model per series | **77.2%** | 86.4% |

- **ARIMA_PLUS beats the seasonal naive** on every period and horizon, but only **ties with the moving average on validation** (1 point better at 7 days). A tie does not justify a heavier model, so the moving average is the method served. ARIMA also under-forecasts on validation (bias about -5%) and its 90% intervals cover only 78 to 80% of days: both would cause stock-outs.
- **Why a flat average holds up**: most series sell 0 to 3 units a day. At this level, one week of history is mostly noise and averaging 28 days removes it; ARIMA wins on low and mid-volume series and HOBBIES, and loses on high-volume series.
- **Cost**: four ARIMA models over 1,200 series billed 3.1 GB, at most $0.88 at BigQuery ML's model-creation rate, under a hard byte cap on every statement.

**What the agent serves.** Totals over the next 1 to 28 days, for 1,200 store series and 600 warehouse series. The interval comes from the method's own errors on totals over the last 24 weeks, and its level was calibrated on the validation months so that 90% of real totals fall inside it:

| Test month | WAPE of the 7-day total | Coverage | WAPE of the 28-day total | Coverage |
| --- | --- | --- | --- | --- |
| Stores | 45.6% | 92.4% | 32.8% | 89.1% |
| Warehouses | 36.5% | 92.2% | 26.5% | 85.2% |

<details>
<summary>An example answer</summary>

> Combien va-t-on vendre de FOODS_3_282 à CA_1 la semaine prochaine ?

With the clock at 2016-01-01, the agent calls `forecast(product="FOODS_3_282", location="CA_1", horizon_days=7)` and answers: about **131 units** from 2 to 8 January 2016, between 20 and 231 units, a range that held for about 90% of past periods; 28-day moving average; observed sales history. The replay then revealed **190 units** sold that week: inside the interval. Asked for 3 months, it says forecasts stop at 28 days and gives the 28-day forecast.

</details>

**Limits.** Intervals at store x product level are wide (20 to 231 units for a week): that is the real uncertainty of a product selling about 20 units a day with promotions and events, and it is what safety stock must cover. ARIMA_PLUS was run with one configuration only (each try costs a model per month). Details: [evals/forecast/NOTES.md](evals/forecast/NOTES.md).

### Live replay

`simulation/replay.py` makes the data move. `--reset` puts the clock back to 2016-01-01; `--advance N` reveals the next N days of sales and prices from `m5` into `live`. Every 7 days, a weekly cycle runs as `forecast-rw`:

```mermaid
flowchart LR
    M[(m5<br/>the future)] -- replay-rw reveals N days --> L[(live<br/>sales up to the clock)]
    L --> C{Every 7 days}
    C --> MO[Monitoring<br/>forecasts issued 7 and 28 days ago<br/>vs sales revealed since]
    MO --> T[(forecast.monitoring<br/>WAPE, bias, coverage, alerts)]
    C --> RE[Retraining<br/>moving average refitted up to the clock]
    RE --> P[(forecast.production_forecasts<br/>served to the agent)]
```

- **Monitoring** scores the forecasts against the sales revealed since, overall, per series type and per category, with the same metrics as the evaluation. Alerts: interval coverage under 80%, bias beyond +/-15%, WAPE more than 25% above the test-month reference, stale or missing sales.
- **Retraining** refits the moving average on all sales up to the clock and republishes the forecasts, every week. The interval level stays the one calibrated on validation; recalibrating is a separate step, to run when coverage drifts.
- **No leak**: the agents' accounts cannot read `m5`; only `replay-rw` can, and it writes only to `live`.

First five weekly cycles (7-day totals, all series):

| Cycle | WAPE | Bias | Coverage |
| --- | --- | --- | --- |
| 2016-01-08 | 36% | -11% | 94% |
| 2016-01-15 | 31% | -8% | 95% |
| 2016-01-22 | 31% | -7% | 96% |
| 2016-01-29 | 29% | -3% | 95% |
| 2016-02-05 | 28% | -3% | 95% |

The first January weeks are under-forecast, and the bias fades by the end of the month. Coverage stays above the 90% target.

## Quickstart

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), a Google Cloud project with BigQuery and Vertex AI, and `gcloud auth application-default login`.

```bash
uv sync

# Data (once): M5 subset, then the simulated layer
uv run data/load_m5.py                 # needs data/raw/m5-forecasting-accuracy.zip, see data/SOURCES.md
uv run simulation/generate.py

# Live replay: clock back to 2016-01-01 (forecasts published as of that day), then reveal days
uv run simulation/replay.py --reset
uv run simulation/replay.py --advance 7   # one week, with monitoring and retraining
uv run simulation/replay.py --status

# Check the semantic layer against BigQuery (schemas, and every example runs)
uv run distributeur/semantic/validate.py

# Ask a question
uv run python -m distributeur.data_agent.ask "Which stores were out of stock on the most products?"

# Evaluate (clock at 2016-01-01), then compare runs
uv run python -m evals.data_agent.run_eval
uv run python -m evals.data_agent.compare_runs evals/data_agent/results/<run1>.json <run2>.json

# Forecasting: baselines, ARIMA_PLUS (trains 4 BigQuery ML models), served forecasts, then ask
uv run python -m evals.forecast.run_baselines
uv run python -m evals.forecast.run_arima
uv run python -m evals.forecast.build_production
uv run python -m distributeur.forecast_agent.ask "How many FOODS_3_282 will CA_1 sell next week?"

# Tests (offline, no Google Cloud call)
uv run pytest
```

Settings go in `distributeur/.env`: `GOOGLE_GENAI_USE_VERTEXAI=TRUE`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION=eu`, and `DATA_AGENT_SERVICE_ACCOUNT` to run the queries as the read-only account.

## Project layout

```
data/                  M5 loader and data sources
simulation/            simulated supply chain layer (seeded), live replay
distributeur/          retailer-side agents
  semantic/            semantic layer, examples, live validation
  data_agent/          data agent: prompt, guardrails, executor, tool
  forecast/            forecasting protocol, baselines, metrics, ARIMA_PLUS, served forecasts,
                       weekly refresh and monitoring
  forecast_agent/      forecasting agent and its forecast tool
fournisseurs/          supplier agents, exposed over A2A (later)
evals/data_agent/      golden questions, metric, runner, results of every run
evals/forecast/        forecast evaluation runners, results and notes
tests/                 offline tests (guardrails, semantic layer, metrics, forecasting, simulation)
infra/                 Terraform (later)
```

## Roadmap

- [x] Data: M5 subset and simulated layer
- [x] S2: data agent, semantic layer, guardrails, evaluation
- [x] S3: forecasting: protocol and baselines, BigQuery ML model, forecasting agent
- [x] Live replay: history up to 2016-01-01, the rest revealed day by day, weekly monitoring and retraining
- [ ] Replenishment agent, supplier agents over A2A, orchestrator
- [ ] Simulator to evaluate decisions (cost, service level), deployment and Terraform

## Data and license

Code under the MIT license. The M5 data belongs to its providers and is used under the Kaggle competition rules (non-commercial): it is never committed, see [data/SOURCES.md](data/SOURCES.md).
