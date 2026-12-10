"""Run a SQL query through the guardrails and return the result together with the SQL executed."""

from __future__ import annotations

import datetime as dt
import decimal
import logging
from typing import Any

from .config import Settings
from .guardrails import (
    DryRunInfo,
    GuardrailError,
    check_dry_run,
    check_static,
    enforce_limit,
)

logger = logging.getLogger(__name__)


def make_client(settings: Settings):
    """BigQuery client, impersonating the read-only service account when one is configured."""
    from google.cloud import bigquery

    credentials = None
    if settings.service_account:
        import google.auth
        from google.auth import impersonated_credentials

        source, _ = google.auth.default()
        credentials = impersonated_credentials.Credentials(
            source_credentials=source,
            target_principal=settings.service_account,
            # Running a query job needs the bigquery scope; read-only access comes from the
            # service account's IAM roles (dataViewer on the allowed datasets only).
            target_scopes=["https://www.googleapis.com/auth/bigquery"],
        )
    return bigquery.Client(
        project=settings.project, location=settings.location, credentials=credentials
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, (dt.date, dt.datetime, dt.time)):
        return value.isoformat()
    if isinstance(value, decimal.Decimal):
        return float(value)
    return value


class SqlRunner:
    """Guarded SQL execution. The client is injected so tests can use a fake one.

    With client=None, the BigQuery client is created on first use, so importing or building
    the agent needs no GCP credentials.
    """

    def __init__(self, client, settings: Settings, semantic_version: int | None = None):
        self._client = client
        self.settings = settings
        self.semantic_version = semantic_version

    @property
    def client(self):
        if self._client is None:
            self._client = make_client(self.settings)
        return self._client

    def dry_run(self, sql: str) -> DryRunInfo:
        from google.cloud import bigquery

        config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        job = self.client.query(sql, job_config=config)
        tables = [
            (t.project, t.dataset_id, t.table_id) for t in (job.referenced_tables or [])
        ]
        return DryRunInfo(
            statement_type=job.statement_type or "",
            referenced_tables=tables,
            bytes_processed=job.total_bytes_processed or 0,
        )

    def run(self, sql: str) -> dict[str, Any]:
        """Return a dict with status ok / refused / error, the SQL executed and the rows.

        status:
          ok       - rows returned.
          refused  - blocked by a guardrail. `retryable` says whether a rewrite may pass.
          error    - BigQuery rejected the SQL (syntax, unknown column...). Retryable.
        """
        import google.auth.exceptions
        from google.api_core import exceptions as gexc
        from google.cloud import bigquery

        base = {"sql_submitted": sql, "semantic_layer_version": self.semantic_version}
        try:
            cleaned = check_static(sql)
            limited = enforce_limit(cleaned, self.settings.row_limit)
            info = self.dry_run(limited)
            check_dry_run(info, self.settings)
        except GuardrailError as exc:
            logger.info("refused (%s): %s", exc.kind, exc.message)
            return {
                **base,
                "status": "refused",
                "reason": exc.kind,
                "message": exc.message,
                "retryable": exc.retryable,
            }
        except google.auth.exceptions.GoogleAuthError as exc:
            logger.error("credentials error: %s", exc)
            return {
                **base,
                "status": "refused",
                "reason": "credentials",
                "message": "The data agent could not authenticate to BigQuery. "
                "Tell the user to check the service account setup.",
                "retryable": False,
            }
        except gexc.Forbidden as exc:
            return {
                **base,
                "status": "refused",
                "reason": "out_of_scope",
                "message": f"Access denied by BigQuery: {exc.message}",
                "retryable": False,
            }
        except gexc.GoogleAPICallError as exc:
            return {
                **base,
                "status": "error",
                "message": exc.message,
                "retryable": True,
            }

        config = bigquery.QueryJobConfig(
            maximum_bytes_billed=self.settings.max_bytes_scanned,
            labels={"agent": "data_agent"},
        )
        try:
            job = self.client.query(limited, job_config=config)
            rows = [
                {k: _json_safe(v) for k, v in dict(row).items()}
                for row in job.result(max_results=self.settings.row_limit)
            ]
        except gexc.GoogleAPICallError as exc:
            return {
                **base,
                "status": "error",
                "sql_executed": limited,
                "message": exc.message,
                "retryable": True,
            }

        logger.info(
            "ran query: %.2f MB, %d rows, semantic layer v%s",
            info.bytes_processed / 1e6,
            len(rows),
            self.semantic_version,
        )
        return {
            **base,
            "status": "ok",
            "sql_executed": limited,
            "bytes_processed": info.bytes_processed,
            "row_count": len(rows),
            "truncated": len(rows) >= self.settings.row_limit,
            "rows": rows,
        }
