"""Calibrate the forecasts the forecasting agent serves, then publish them.

Usage:
    uv run python -m evals.forecast.build_production             # calibrate, score, write, publish
    uv run python -m evals.forecast.build_production --no-write  # calibrate and score only

Steps:
1. Series: product x store (1,200) and product x warehouse (600, the sum of the stores it serves).
2. Calibrate the interval level on the validation folds (target: 90% of real totals inside).
3. Score that level on the test fold: WAPE and coverage of 7 and 28-day totals.
4. Write the level to `forecast.calibration` and the test WAPE to
   `forecast.calibration_reference` (the reference the weekly monitoring compares against).
5. Publish forecasts as of the replay clock (distributeur/forecast/refresh.py).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from distributeur.forecast import bq, refresh
from distributeur.forecast.production import (
    TARGET_COVERAGE,
    actual_totals,
    calibrate_level,
    coverage_of_totals,
    totals_with_interval,
    with_warehouses,
)
from distributeur.forecast.protocol import FOLDS, HISTORY_END, MAX_HORIZON, DemandMatrix

HERE = Path(__file__).parent
RESULTS = HERE / "results"
METHOD = "moving_average_28d"

LOCATIONS_SQL = f"""
SELECT location_id, warehouse_id
FROM `{bq.PROJECT}.sim.locations`
WHERE location_type = 'store'
"""


def wape_of_totals(actual: np.ndarray, point: np.ndarray, h: int) -> float:
    return float(
        np.abs(actual[:, h - 1] - point[:, h - 1]).sum() / actual[:, h - 1].sum()
    )


def score_fold(units, day_index, fold, level, location_type, types) -> dict:
    origin = day_index(fold.origin)
    history = units[:, : origin + 1]
    actual = actual_totals(units[:, origin + 1 : origin + 1 + MAX_HORIZON])
    point, lower, upper = totals_with_interval(history, level)
    out = {}
    for kind in ("store", "warehouse"):
        mask = types == kind
        cov = coverage_of_totals(actual[mask], lower[mask], upper[mask])
        for h in (7, 28):
            out[f"{kind}_{h}d"] = {
                "wape": wape_of_totals(actual[mask], point[mask], h),
                "coverage": cov[h],
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    client = bq.make_client()
    matrix = DemandMatrix.from_long(bq.load_sales(client))
    store_to_wh = {
        r.location_id: r.warehouse_id for r in client.query(LOCATIONS_SQL).result()
    }
    series, units = with_warehouses(matrix, store_to_wh)
    types = series["location_type"].to_numpy()

    validation = [f for f in FOLDS if f.role == "validation"]
    folds_data = []
    for fold in validation:
        o = matrix.day_index(fold.origin)
        folds_data.append((units[:, : o + 1], units[:, o + 1 : o + 1 + MAX_HORIZON]))
    level, table = calibrate_level(folds_data)
    print(f"Calibrated level: {level} (validation coverage by level: {table})")

    scores = {
        f.name: score_fold(units, matrix.day_index, f, level, None, types)
        for f in FOLDS
    }
    meta = {
        "run_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "method": METHOD,
        "target_coverage": TARGET_COVERAGE,
        "interval_level": level,
        "validation_coverage_by_level": table,
        "series": {
            "store": int((types == "store").sum()),
            "warehouse": int((types == "warehouse").sum()),
        },
        "trained_through": HISTORY_END.isoformat(),
    }
    write_report(meta, scores)

    if args.no_write:
        return
    built_at = dt.datetime.now(dt.UTC)
    bq.write_table(
        client,
        pd.DataFrame(
            [
                {
                    "built_at": built_at,
                    "method": METHOD,
                    "interval_level": level,
                    "target_coverage": TARGET_COVERAGE,
                    "history_end": HISTORY_END,
                }
            ]
        ),
        "calibration",
        "Interval level of the served forecasts, calibrated on the validation folds "
        "(evals/forecast/build_production.py).",
    )
    test = scores[FOLDS[-1].name]
    bq.write_table(
        client,
        pd.DataFrame(
            [
                {
                    "location_type": key.split("_")[0],
                    "horizon_days": int(key.split("_")[1].rstrip("d")),
                    "wape": v["wape"],
                    "coverage": v["coverage"],
                    "built_at": built_at,
                }
                for key, v in test.items()
            ]
        ),
        "calibration_reference",
        "WAPE and coverage of the served forecasts on the test month: the reference for "
        "the weekly monitoring.",
    )
    today = bq.replay_today(client)
    rows = refresh.refresh(client, today)
    print(f"Published {rows:,} forecasts as of {today}")


def write_report(meta: dict, scores: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "production.json").write_text(
        json.dumps({"meta": meta, "scores": scores}, indent=2), encoding="utf-8"
    )
    lines = [
        "# Served forecasts: totals over 7 and 28 days",
        "",
        (
            f"Method {meta['method']}, interval level {meta['interval_level']:.0%} chosen on the "
            f"validation folds to cover {meta['target_coverage']:.0%} of real totals. "
            f"{meta['series']['store']} store series, {meta['series']['warehouse']} warehouse series."
        ),
        "",
        "Validation coverage by level: "
        + ", ".join(
            f"{float(k):.0%} -> {v:.1%}"
            for k, v in meta["validation_coverage_by_level"].items()
        ),
        "",
        "| Fold | Series | Total over | WAPE | Coverage |",
        "|---|---|---|---|---|",
    ]
    for fold, s in scores.items():
        for key, v in s.items():
            kind, horizon = key.split("_")
            lines.append(
                f"| {fold} | {kind} | {horizon} | {v['wape']:.1%} | {v['coverage']:.1%} |"
            )
    path = RESULTS / "production.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
