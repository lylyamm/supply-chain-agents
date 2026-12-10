"""Deterministic SQL guardrails. None of them depends on the LLM.

Two layers:
  1. Static checks on the SQL text: one read-only statement, no DDL/DML/scripting.
  2. Checks on the BigQuery dry-run: statement type, referenced tables (authoritative, resolved
     by BigQuery itself, so aliases, CTEs and views cannot hide a table) and bytes scanned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import Settings


class GuardrailError(Exception):
    """A query refused before execution.

    kind:
      out_of_scope  - not a read-only query on the allowed datasets. Final: the agent must refuse.
      too_expensive - scans more than the byte cap. The agent may rewrite it with tighter filters.
      select_star   - uses SELECT * or alias.*. The agent may rewrite it with explicit columns.
    """

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message

    @property
    def retryable(self) -> bool:
        return self.kind in ("too_expensive", "select_star")


FORBIDDEN_KEYWORDS = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "MERGE",
    "TRUNCATE",
    "CREATE",
    "DROP",
    "ALTER",
    "GRANT",
    "REVOKE",
    "EXPORT",
    "LOAD",
    "CALL",
    "EXECUTE",
    "DECLARE",
    "SET",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
)
FORBIDDEN = re.compile(r"\b(" + "|".join(FORBIDDEN_KEYWORDS) + r")\b", re.IGNORECASE)
# A "*" projection: right after SELECT [DISTINCT|ALL] or after a comma, optionally qualified
# (t.* or `proj.ds.t`.*). COUNT(*) and multiplications (a * b) do not match.
STAR_PROJECTION = re.compile(
    r"(?:\bSELECT\s+(?:DISTINCT\s+|ALL\s+|AS\s+STRUCT\s+)?|,\s*)(?:(?:`[^`]*`|\w+)\s*\.\s*)*\*",
    re.IGNORECASE,
)
TOP_LEVEL_LIMIT = re.compile(r"\bLIMIT\s+(\d+)(\s+OFFSET\s+\d+)?\s*$", re.IGNORECASE)


def _scan(sql: str) -> tuple[str, str]:
    """Remove comments and return (clean, masked), two strings of equal length.

    `masked` replaces the content of string literals with underscores, so keyword and ";"
    checks never match text inside a string. Backtick identifiers are kept as they are
    (table names stay visible) but comment markers inside them are ignored.
    """
    clean, masked = [], []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if sql.startswith("--", i) or ch == "#":
            while i < n and sql[i] != "\n":
                i += 1
        elif sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            i = n if end == -1 else end + 2
        elif ch in ("'", '"', "`"):
            quote = sql[i : i + 3] if sql[i : i + 3] in ("'''", '"""') else ch
            j = i + len(quote)
            while j < n and not sql.startswith(quote, j):
                j += 2 if sql[j] == "\\" and ch != "`" else 1
            j = min(j + len(quote), n)
            literal = sql[i:j]
            clean.append(literal)
            if ch == "`":
                masked.append(literal)
            elif literal.endswith(quote) and len(literal) >= 2 * len(quote):
                masked.append(quote + "_" * (len(literal) - 2 * len(quote)) + quote)
            else:  # unterminated literal: mask everything, BigQuery will reject it
                masked.append("_" * len(literal))
            i = j
        else:
            clean.append(ch)
            masked.append(ch)
            i += 1
    return "".join(clean), "".join(masked)


def normalize(sql: str) -> tuple[str, str]:
    """Strip comments, surrounding whitespace and trailing semicolons. Returns (clean, masked)."""
    clean, masked = _scan(sql)
    # Trim both strings identically so positions keep matching.
    left = len(masked) - len(masked.lstrip())
    clean, masked = clean[left:], masked[left:]
    while True:
        stripped = masked.rstrip()
        stripped = stripped.removesuffix(";")
        if stripped == masked:
            break
        masked, clean = stripped, clean[: len(stripped)]
    return clean, masked


def check_static(sql: str) -> str:
    """Return the normalized SQL, or raise GuardrailError(out_of_scope)."""
    cleaned, masked = normalize(sql)
    if not cleaned:
        raise GuardrailError("out_of_scope", "Empty query.")
    if ";" in masked:
        raise GuardrailError("out_of_scope", "Only one SQL statement is allowed.")
    if not re.match(r"(?i)^\(*\s*(SELECT|WITH)\b", masked):
        raise GuardrailError("out_of_scope", "Only SELECT queries are allowed.")
    found = FORBIDDEN.search(masked)
    if found:
        raise GuardrailError(
            "out_of_scope",
            f"Keyword {found.group(1).upper()} is not allowed: read-only access.",
        )
    if re.search(r"(?i)INFORMATION_SCHEMA", masked):
        raise GuardrailError(
            "out_of_scope", "INFORMATION_SCHEMA is outside the allowed datasets."
        )
    if STAR_PROJECTION.search(masked):
        raise GuardrailError(
            "select_star",
            "SELECT * is not allowed: list only the columns needed to answer.",
        )
    return cleaned


def enforce_limit(sql: str, row_limit: int) -> str:
    """Make sure the outermost query returns at most row_limit rows.

    An existing top-level LIMIT above row_limit is lowered; a missing one is appended. A LIMIT
    inside a subquery is not top level (the query then ends with ")"), so one is appended.
    """
    sql, masked = normalize(sql)
    match = TOP_LEVEL_LIMIT.search(masked)
    if match:
        if int(match.group(1)) <= row_limit:
            return sql
        start, end = match.span(1)
        return sql[:start] + str(row_limit) + sql[end:]
    return f"{sql}\nLIMIT {row_limit}"


@dataclass(frozen=True)
class DryRunInfo:
    statement_type: str
    referenced_tables: list[tuple[str, str, str]]  # (project, dataset, table)
    bytes_processed: int


def check_dry_run(info: DryRunInfo, settings: Settings) -> None:
    """Raise GuardrailError if the dry-run shows the query is out of scope or too expensive."""
    if info.statement_type != "SELECT":
        raise GuardrailError(
            "out_of_scope", f"Statement type {info.statement_type} is not allowed."
        )
    for project, dataset, table in info.referenced_tables:
        if project != settings.project or dataset not in settings.allowed_datasets:
            raise GuardrailError(
                "out_of_scope",
                f"Table {project}.{dataset}.{table} is outside the allowed datasets "
                f"({', '.join(sorted(settings.allowed_datasets))}).",
            )
    if info.bytes_processed > settings.max_bytes_scanned:
        raise GuardrailError(
            "too_expensive",
            f"The query would scan {info.bytes_processed / 1e6:.1f} MB, above the "
            f"{settings.max_bytes_scanned / 1e6:.0f} MB cap. Filter on date, store or product.",
        )
