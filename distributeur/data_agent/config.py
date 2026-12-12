"""Settings of the data agent, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    project: str = "sca-retail-lilia"
    location: str = "EU"
    # Only these datasets may be read. Anything else is refused before execution.
    allowed_datasets: frozenset[str] = frozenset({"live", "sim"})
    # A query whose dry-run scans more than this is refused. The full live.sales table is under 100 MB.
    max_bytes_scanned: int = 50_000_000
    # Every query returns at most this many rows (a LIMIT is added or lowered).
    row_limit: int = 100
    # After a failed query the agent may correct its SQL this many times per question.
    max_corrections: int = 2
    # Service account to impersonate for BigQuery (read-only). None = application default credentials.
    service_account: str | None = None
    model: str = "gemini-3.8-flash"

    @classmethod
    def from_env(cls) -> Settings:
        default = cls()
        datasets = os.getenv("DATA_AGENT_ALLOWED_DATASETS")
        return cls(
            project=os.getenv("DATA_AGENT_PROJECT", default.project),
            location=os.getenv("DATA_AGENT_LOCATION", default.location),
            allowed_datasets=frozenset(d.strip() for d in datasets.split(","))
            if datasets
            else default.allowed_datasets,
            max_bytes_scanned=int(
                os.getenv("DATA_AGENT_MAX_BYTES", default.max_bytes_scanned)
            ),
            row_limit=int(os.getenv("DATA_AGENT_ROW_LIMIT", default.row_limit)),
            max_corrections=int(
                os.getenv("DATA_AGENT_MAX_CORRECTIONS", default.max_corrections)
            ),
            service_account=os.getenv("DATA_AGENT_SERVICE_ACCOUNT") or None,
            model=os.getenv("DATA_AGENT_MODEL", default.model),
        )
