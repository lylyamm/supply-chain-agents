"""Execution accuracy: does the agent's query result match the reference query result?

Rules:
  - Every reference column must match one distinct predicted column; extra predicted columns
    are allowed (the agent may add context such as a name or a count).
  - Column names are ignored: columns are matched on their values.
  - Rows are compared as a multiset, or as a sequence when order_matters is true.
  - Numbers are compared after rounding to `decimals`; dates as ISO strings; strings trimmed.

Lenient mode (allow_extra_rows=True) also accepts extra predicted rows, as long as every
reference row is there: the agent returned the answer plus context (a full ranking, a
breakdown with a total). It is reported next to the strict score, never instead of it.
"""

from __future__ import annotations

import datetime as dt
import decimal
import itertools
from collections import Counter
from typing import Any

MAX_MAPPINGS = 200


def normalize(value: Any, decimals: int) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float, decimal.Decimal)):
        rounded = round(float(value), decimals)
        return 0.0 if rounded == 0 else rounded  # -0.0 == 0.0
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    if isinstance(value, str):
        return value.strip()
    return str(value)


def _column(rows: list[dict], name: str, decimals: int) -> list:
    return [normalize(row.get(name), decimals) for row in rows]


def compare(
    reference: list[dict],
    predicted: list[dict],
    decimals: int = 2,
    order_matters: bool = False,
    allow_extra_rows: bool = False,
) -> tuple[bool, str]:
    """Return (match, reason)."""
    if allow_extra_rows:
        order_matters = False
        if len(predicted) < len(reference):
            return False, f"row count {len(predicted)} < expected {len(reference)}"
    elif len(reference) != len(predicted):
        return False, f"row count {len(predicted)} != expected {len(reference)}"
    if not reference:
        return True, "both empty"

    ref_cols = list(reference[0].keys())
    pred_cols = list(predicted[0].keys())
    ref_values = {c: _column(reference, c, decimals) for c in ref_cols}
    pred_values = {c: _column(predicted, c, decimals) for c in pred_cols}

    candidates = []
    for rc in ref_cols:
        target = Counter(ref_values[rc])
        matches = [
            pc
            for pc in pred_cols
            if (
                not target - Counter(pred_values[pc])
                if allow_extra_rows
                else Counter(pred_values[pc]) == target
            )
        ]
        if not matches:
            return False, f"no predicted column matches reference column '{rc}'"
        candidates.append(matches)

    expected = list(zip(*(ref_values[c] for c in ref_cols)))
    for n, mapping in enumerate(itertools.product(*candidates)):
        if n >= MAX_MAPPINGS:
            break
        if len(set(mapping)) != len(mapping):
            continue
        got = list(zip(*(pred_values[c] for c in mapping)))
        if allow_extra_rows:
            ok = not Counter(expected) - Counter(got)
        elif order_matters:
            ok = got == expected
        else:
            ok = Counter(got) == Counter(expected)
        if ok:
            return True, "match"
    return False, "columns match one by one but rows do not line up"
