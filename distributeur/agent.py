from .data_agent.agent import build_data_agent

# Until the orchestrator exists (S3), the data agent is the entry point.
root_agent = build_data_agent()
