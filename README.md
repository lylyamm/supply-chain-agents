# supply-chain-agents

Multi-agent supply chain control tower on GCP (Google ADK, BigQuery, A2A): data, forecasting and replenishment agents, evaluated in a simulator.

## Structure

- `distributeur/`: retailer-side agents (orchestrator, data, forecasting, replenishment)
- `fournisseurs/`: supplier agents, exposed over A2A
- `simulation/`: simulated world and evaluation harness
- `evals/`: golden questions and ADK eval sets
- `infra/`: Terraform
