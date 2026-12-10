# supply-chain-agents

Multi-agent supply chain control tower on GCP (Google ADK, BigQuery, A2A): data, forecasting and replenishment agents, evaluated in a simulator.

## Structure

- `distributeur/`: retailer-side agents (orchestrator, data, forecasting, replenishment)
- `fournisseurs/`: supplier agents, exposed over A2A
- `simulation/`: simulated world and evaluation harness
- `evals/`: golden questions and ADK eval sets
- `infra/`: Terraform

## Results

Data agent (NL2SQL), execution accuracy on 30 golden questions (`evals/data_agent/`):
30/30 strict in each of 3 passes (easy 7/7, medium 14/14, hard 9/9), gemini-3.8-flash, semantic layer v2.
Same results in every pass; the SQL text varies, the bytes scanned do not.
See `evals/data_agent/NOTES.md` for typical failures and limits.
