# supply-chain-agents

A supply chain control tower for a retailer, built as a team of AI agents on Google Cloud (Google ADK, BigQuery, Vertex AI, A2A). Each agent has one job (answering data questions, forecasting demand, proposing replenishment orders) and is evaluated with numbers before it is trusted.

- **Ask the data in plain language** and get an answer, the figure first, with the SQL that produced it. The agent queries real Walmart sales (M5) and a simulated supply chain (warehouses, suppliers, stock), never writes, and refuses what the data cannot answer.
- **Forecast demand** per product, store or warehouse over the next 1 to 28 days, with an interval that held for about 90% of past periods. The agent calls a forecast tool and never computes a number itself.
- **Propose replenishment orders** that trade off cost, lead time and stock-out risk, negotiated with supplier agents over A2A, and evaluated in a simulator (later phases).

**Status:** phases S2 and S3 done. The data agent scores **30/30** on 30 reference questions, in each of 3 runs. The forecasting agent serves forecasts evaluated on a time-based protocol, where a 28-day moving average beat both a seasonal naive and BigQuery ML ARIMA_PLUS on the validation months (see [Results](#results)). Replenishment is next.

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
| BigQuery dry run (free) | tables outside the `m5` and `sim` datasets, resolved by BigQuery itself, so aliases and CTEs cannot hide a table; queries scanning more than 50 MB |
| Execution | a billing cap (`maximum_bytes_billed`), a 100-row limit, a label on every job for cost tracking |
| IAM | the agent runs as its own service account, `data-agent-ro`, with read access to the two datasets and the right to run jobs, nothing else. A write is refused by BigQuery even if every check above failed. No key file: the developer impersonates the account. |

**Forecasting agent**

- **One tool, no SQL**: `forecast(product, location, horizon_days)` checks its arguments in code (unknown product with suggestions, unknown location, horizon from 1 to 28 days) and reads one row of `forecast.production_forecasts` with a parameterised query.
- **The code calculates, the LLM explains**: the agent turns "next week" or "the next 4 weeks" into a horizon, calls the tool, and answers with the figure, its interval and the period. It is told never to add up, scale or round a forecast; beyond 28 days it says so and gives the longest forecast available.
- **Stores and warehouses**: a warehouse forecast is the forecast of the summed demand of the stores it serves, with its own interval, not the sum of store intervals.
- **Its own service account**, `forecast-rw`: reads `m5` and `sim`, writes only to the `forecast` dataset (verified: a write to `m5` is refused).

## The data

Two BigQuery datasets in the EU region, kept apart so that simulated data can never be mistaken for observed data.

- **`m5`, observed**: real Walmart sales from the [M5 Forecasting](https://www.kaggle.com/competitions/m5-forecasting-accuracy) competition. A reproducible subset: the 4 California stores (CA_1 to CA_4), 300 products across 7 departments, daily from 2011-01-29 to 2016-05-22. Loaded by `data/load_m5.py`, which checks the archive's fingerprint (see [data/SOURCES.md](data/SOURCES.md) for the license).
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

`SALES`, `CALENDAR` and `PRICES` are in `m5` (observed); the other tables are in `sim` (simulated). Only the main columns are shown: the full description of every column, grain and join is in [distributeur/semantic/semantic_layer.yaml](distributeur/semantic/semantic_layer.yaml).

## How it works

```mermaid
flowchart LR
    U[Question in French or English] --> A[Data agent<br/>Gemini on Vertex AI]
    S[(Semantic layer<br/>tables, joins, rules, 31 terms<br/>+ 20 validated examples)] --> A
    A -- SQL --> G{Guardrails<br/>static check, dry run}
    G -- refused, with the reason --> A
    G -- accepted --> B[(BigQuery<br/>m5 + sim, read-only account)]
    B -- rows or error --> A
    A --> R[Answer: figure first,<br/>explanation, SQL executed]
```

1. **Semantic layer** (`distributeur/semantic/`). The agent's instructions are built from a YAML file: datasets and their provenance, the 10 tables with their columns and grain, 13 allowed joins with their cardinality, 3 forbidden joins, query rules, and the glossary. 20 question-to-SQL examples show the house style; each one is run against BigQuery by `validate.py`. The layer has a version number, written in every evaluation result, so scores can be compared across versions.
2. **Agent** (`distributeur/data_agent/`). An ADK `LlmAgent` with a single tool, `run_sql`. The tool runs the guardrails, executes the query and returns the rows, or a refusal saying whether the agent may retry. A correction budget, kept per question, stops loops.
3. **Business terms that are not in the data**: M5 has no stock history and no orders. Rather than invent them, the glossary marks them: a *stock-out* is read from the simulated stock snapshot; a *suspected stock-out* in the sales history is 7 or more days without sales on a product that sold at least one unit a day before; the *fill rate* is not available until the simulator produces orders, and the agent says so.

## Results

### Data agent

30 reference questions written for this evaluation, none of them among the agent's examples: 7 easy, 14 medium, 9 hard, including 3 that must be refused and joins across both datasets (sales grouped by warehouse, a store's stock against its warehouse's, products offered by several suppliers).

**Measure: execution accuracy.** The agent's query is run and its rows are compared with those of a reference query: every reference column must be found, matched by value, with the same rows. Extra context columns are allowed, extra rows are not. The SQL text is not compared, since two different queries can both be right. A refusal question is right when no query ran.

| Level | Run 1 | Run 2 | Run 3 |
| --- | --- | --- | --- |
| Easy | 7 / 7 | 7 / 7 | 7 / 7 |
| Medium | 14 / 14 | 14 / 14 | 14 / 14 |
| Hard | 9 / 9 | 9 / 9 | 9 / 9 |
| **Total** | **30 / 30** | **30 / 30** | **30 / 30** |

Model `gemini-3.8-flash` (Vertex AI, EU), semantic layer v2, about 30 minutes per run.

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

**Protocol.** 1,200 daily series (store x product). The model sees every day up to an origin and is scored on the next 28 days, never the reverse. Three validation months (February, March and April 2016) are used to choose; the last month (2016-04-25 to 2016-05-22) is the test, reported once. Horizons of 7 and 28 days. Metrics: WAPE (sum of absolute errors / sum of sales, defined despite the 57% of days without a sale), bias, and the coverage of a 90% interval.

| WAPE at 28 days, daily forecasts | Validation (mean of 3 months) | Test month |
| --- | --- | --- |
| Seasonal naive (last week repeated) | 91.6% | 91.6% |
| **Moving average, 28 days** | **77.4%** | 80.5% |
| BigQuery ML ARIMA_PLUS, one model per series | 80.3% | **78.5%** |

- **ARIMA_PLUS beats the seasonal naive** on every month and horizon, but **not the moving average on validation**. It wins on the test month, which the protocol does not use to choose, so the moving average is the method served. ARIMA also under-forecasts (bias -5 to -9%) and its 90% intervals cover only 77% of days: both would cause stock-outs.
- **Why a flat average wins**: most series sell 0 to 3 units a day. At this level, one week of history is mostly noise and averaging 28 days removes it; ARIMA wins on low-volume series in the test month and loses on high-volume FOODS series in validation.
- **Cost**: four ARIMA models over 1,200 series billed 3.4 GB in total, at most $0.96 at BigQuery ML's model-creation rate, under a hard byte cap on every statement.

**What the agent serves.** Totals over the next 1 to 28 days, for 1,200 store series and 600 warehouse series. The interval comes from the method's own errors on totals over the last 24 weeks, and its level was calibrated on the validation months so that 90% of real totals fall inside it:

| Test month | WAPE of the 7-day total | Coverage | WAPE of the 28-day total | Coverage |
| --- | --- | --- | --- | --- |
| Stores | 41.8% | 93.5% | 33.3% | 87.8% |
| Warehouses | 33.6% | 93.5% | 27.7% | 88.8% |

<details>
<summary>An example answer</summary>

> Combien va-t-on vendre de FOODS_3_282 à CA_1 la semaine prochaine ?

The agent calls `forecast(product="FOODS_3_282", location="CA_1", horizon_days=7)` and answers: about **155 units** from 23 to 29 May 2016, between 43 and 292 units, a range that held for about 90% of past periods; 28-day moving average; observed sales history. Asked for 3 months, it says forecasts stop at 28 days and gives the 28-day forecast.

</details>

**Limits.** Intervals at store x product level are wide (43 to 292 units for a week): that is the real uncertainty of a product selling about 20 units a day with promotions and events, and it is what safety stock must cover. ARIMA_PLUS was run with one configuration only (each try costs a model per month). Details: [evals/forecast/NOTES.md](evals/forecast/NOTES.md).

## Quickstart

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), a Google Cloud project with BigQuery and Vertex AI, and `gcloud auth application-default login`.

```bash
uv sync

# Data (once): M5 subset, then the simulated layer
uv run data/load_m5.py                 # needs data/raw/m5-forecasting-accuracy.zip, see data/SOURCES.md
uv run simulation/generate.py

# Check the semantic layer against BigQuery (schemas, and every example runs)
uv run distributeur/semantic/validate.py

# Ask a question
uv run python -m distributeur.data_agent.ask "Which stores were out of stock on the most products?"

# Evaluate (about 30 min), then compare runs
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
simulation/            simulated supply chain layer (seeded)
distributeur/          retailer-side agents
  semantic/            semantic layer, examples, live validation
  data_agent/          data agent: prompt, guardrails, executor, tool
  forecast/            forecasting protocol, baselines, metrics, ARIMA_PLUS, served forecasts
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
- [ ] Replenishment agent, supplier agents over A2A, orchestrator
- [ ] Simulator to evaluate decisions (cost, service level), deployment and Terraform

## Data and license

Code under the MIT license. The M5 data belongs to its providers and is used under the Kaggle competition rules (non-commercial): it is never committed, see [data/SOURCES.md](data/SOURCES.md).
