"""Calibrate the forecasts the forecasting agent serves, then publish them.

Usage:
    uv run python -m evals.forecast.build_production             # calibrate, score, write, publish
    uv run python -m evals.forecast.build_production --no-write  # calibrate and score only

Steps:
1. Series: product x store (1,200) and product x warehouse (600, the sum of the stores it serves).
2. For each fold, train the global LightGBM model up to its origin and forecast the totals
   over 1 to 28 days, with the errors of its replays over the 24 weeks before the origin.
3. Calibrate the interval level on the validation folds (target: 90% of real totals inside),
   and score that level on every fold: WAPE and coverage of 7 and 28-day totals, next to
   the 28-day moving average for comparison.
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

from distributeur.forecast import bq, gbm, refresh
from distributeur.forecast.production import (
    TARGET_COVERAGE,
    actual_totals,
    calibrate_from_errors,
    coverage_of_totals,
    gbm_totals,
    interval,
    totals_with_interval,
    warehouse_groups,
    with_warehouses,
)
from distributeur.forecast.protocol import FOLDS, HISTORY_END, MAX_HORIZON, DemandMatrix

HERE = Path(__file__).parent
RESULTS = HERE / "results"
METHOD = refresh.METHOD

LOCATIONS_SQL = f"""
SELECT location_id, warehouse_id
FROM `{bq.PROJECT}.sim.locations`
WHERE location_type = 'store'
"""


def wape_of_totals(actual: np.ndarray, point: np.ndarray, h: int) -> float:
    return float(
        np.abs(actual[:, h - 1] - point[:, h - 1]).sum() / actual[:, h - 1].sum()
    )


def score_totals(actual, point, lower, upper, types) -> dict:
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
    inputs = gbm.Inputs.build(matrix, bq.load_calendar(client), bq.load_prices(client))
    store_to_wh = {
        r.location_id: r.warehouse_id for r in client.query(LOCATIONS_SQL).result()
    }
    series, groups = warehouse_groups(matrix, store_to_wh)
    _, units = with_warehouses(matrix, store_to_wh)
    types = series["location_type"].to_numpy()

    per_fold = {}
    for fold in FOLDS:
        o = matrix.day_index(fold.origin)
        point, errors, _ = gbm_totals(inputs, o, groups)
        per_fold[fold.name] = (o, point, errors, units[:, o + 1 : o + 1 + MAX_HORIZON])
        print(f"{fold.name}: model trained and replayed", flush=True)
    level, table = calibrate_from_errors(
        [per_fold[f.name][1:] for f in FOLDS if f.role == "validation"]
    )
    print(f"Calibrated level: {level} (validation coverage by level: {table})")

    scores, baseline = {}, {}
    for name, (o, point, errors, actual_days) in per_fold.items():
        actual = actual_totals(actual_days)
        scores[name] = score_totals(
            actual, point, *interval(point, errors, level), types
        )
        ma = totals_with_interval(units[:, : o + 1], level)
        baseline[name] = score_totals(actual, *ma, types)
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
    write_report(meta, scores, baseline)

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


def write_report(meta: dict, scores: dict, baseline: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "production.json").write_text(
        json.dumps(
            {"meta": meta, "scores": scores, "moving_average_28d": baseline}, indent=2
        ),
        encoding="utf-8",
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
        "Moving average columns: the 28-day moving average with its own errors, same level.",
        "",
        "| Fold | Series | Total over | WAPE | Coverage | WAPE moving avg | Coverage moving avg |",
        "|---|---|---|---|---|---|---|",
    ]
    for fold, s in scores.items():
        for key, v in s.items():
            kind, horizon = key.split("_")
            b = baseline[fold][key]
            lines.append(
                f"| {fold} | {kind} | {horizon} | {v['wape']:.1%} | {v['coverage']:.1%} "
                f"| {b['wape']:.1%} | {b['coverage']:.1%} |"
            )
    path = RESULTS / "production.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
