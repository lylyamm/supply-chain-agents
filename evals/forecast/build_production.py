"""Calibrate and publish the forecasts the forecasting agent serves.

Usage:
    uv run python -m evals.forecast.build_production             # calibrate, score, write forecast.production_forecasts
    uv run python -m evals.forecast.build_production --no-write  # calibrate and score only

Steps:
1. Series: product x store (1,200) and product x warehouse (600, the sum of the stores it serves).
2. Calibrate the interval level on the validation folds (target: 90% of real totals inside).
3. Score that level on the test fold: WAPE and coverage of 7 and 28-day totals.
4. Refit on the whole history (through 2016-05-22) and write one row per series and horizon
   (1 to 28 days) to `forecast.production_forecasts`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from distributeur.forecast import bq
from distributeur.forecast.production import (
    TARGET_COVERAGE,
    actual_totals,
    calibrate_level,
    coverage_of_totals,
    totals_with_interval,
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


def with_warehouses(matrix: DemandMatrix, store_to_wh: dict[str, str]):
    """Stack store series and warehouse series (sum of the stores each warehouse serves)."""
    stores = matrix.series.assign(
        location_id=matrix.series["store_id"], location_type="store"
    )
    wh = stores["store_id"].map(store_to_wh)
    keys = pd.DataFrame({"item_id": stores["item_id"], "location_id": wh})
    grouped = keys.groupby(["item_id", "location_id"], sort=True).indices
    wh_series = pd.DataFrame(
        [
            {"item_id": i, "location_id": w, "location_type": "warehouse"}
            for i, w in grouped
        ]
    )
    wh_units = np.stack([matrix.units[idx].sum(axis=0) for idx in grouped.values()])
    series = pd.concat(
        [stores[["item_id", "location_id", "location_type"]], wh_series],
        ignore_index=True,
    )
    return series, np.vstack([matrix.units, wh_units])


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

    point, lower, upper = totals_with_interval(units, level)
    n = len(series)
    h = np.tile(np.arange(1, MAX_HORIZON + 1), n)
    start = HISTORY_END + dt.timedelta(days=1)
    frame = (
        series.loc[np.repeat(np.arange(n), MAX_HORIZON)]
        .reset_index(drop=True)
        .assign(
            horizon_days=h,
            period_start=start,
            period_end=[start + dt.timedelta(days=int(d) - 1) for d in h],
            forecast_units=point.ravel(),
            lower_units=lower.ravel(),
            upper_units=upper.ravel(),
            interval_level=level,
            method=METHOD,
            trained_through=HISTORY_END,
        )
    )
    if not args.no_write:
        table_id = bq.write_table(
            client,
            frame,
            "production_forecasts",
            "Forecast of total units over the next 1 to 28 days after 2016-05-22, per product "
            "and store or warehouse, with an interval calibrated to cover 90% of real totals. "
            "Served by the forecasting agent. Written by evals/forecast/build_production.py.",
        )
        print(f"Wrote {len(frame):,} rows to {table_id}")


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
