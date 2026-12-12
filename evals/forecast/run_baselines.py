"""Score the baselines on every fold of the protocol.

Usage:
    uv run python -m evals.forecast.run_baselines             # score, write results and forecast.baseline_forecasts
    uv run python -m evals.forecast.run_baselines --no-write  # score only, nothing written to BigQuery

Reads live.sales up to the cutoff once (about 65 MB) as forecast-rw. Writes evals/forecast/results/baselines.{json,md}
and the forecasts with their intervals to `forecast.baseline_forecasts`, for comparison with
later models.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from distributeur.forecast import bq
from distributeur.forecast.baselines import METHODS, forecast
from distributeur.forecast.metrics import score
from distributeur.forecast.protocol import (
    FOLDS,
    HORIZONS,
    INTERVAL_LEVEL,
    MAX_HORIZON,
    DemandMatrix,
    check_folds,
)

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def evaluate(matrix: DemandMatrix) -> tuple[list[dict], pd.DataFrame]:
    """Metrics per fold, method, horizon (all series and per category), and the forecasts."""
    check_folds()
    rows, frames = [], []
    cats = matrix.series["cat_id"].to_numpy()
    for fold in FOLDS:
        history, actual = matrix.history(fold), matrix.actuals(fold)
        for name, method in METHODS.items():
            fc = forecast(method, history)
            for horizon in HORIZONS:
                groups = {"all": slice(None)} | {
                    c: cats == c for c in sorted(set(cats))
                }
                for group, mask in groups.items():
                    rows.append(
                        {
                            "fold": fold.name,
                            "role": fold.role,
                            "method": name,
                            "horizon": horizon,
                            "group": group,
                            **score(
                                actual[mask],
                                fc.point[mask],
                                fc.lower[mask],
                                fc.upper[mask],
                                horizon,
                            ),
                        }
                    )
            frames.append(long_forecasts(matrix, fold, name, fc, actual))
    return rows, pd.concat(frames, ignore_index=True)


def long_forecasts(matrix, fold, method, fc, actual) -> pd.DataFrame:
    n_series = len(matrix.series)
    dates = [fold.first_day + dt.timedelta(days=h) for h in range(MAX_HORIZON)]
    frame = matrix.series[["store_id", "item_id"]].loc[
        np.repeat(np.arange(n_series), MAX_HORIZON)
    ]
    return frame.reset_index(drop=True).assign(
        fold=fold.name,
        origin=fold.origin,
        method=method,
        date=dates * n_series,
        horizon_day=list(range(1, MAX_HORIZON + 1)) * n_series,
        forecast=fc.point.ravel(),
        lower=fc.lower.ravel(),
        upper=fc.upper.ravel(),
        actual=actual.ravel(),
    )


def summary_table(rows: list[dict], role: str) -> pd.DataFrame:
    frame = pd.DataFrame([r for r in rows if r["role"] == role and r["group"] == "all"])
    return (
        frame.groupby(["method", "horizon"])[["wape", "bias", "coverage", "width"]]
        .mean()
        .reset_index()
    )


def pct(x: float) -> str:
    return f"{x:.1%}"


def write_report(rows: list[dict], meta: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "baselines.json").write_text(
        json.dumps({"meta": meta, "rows": rows}, indent=2, default=str),
        encoding="utf-8",
    )
    lines = [
        "# Baselines",
        "",
        (
            f"Run {meta['run_at']}, {meta['series']} series (store x item), "
            f"{INTERVAL_LEVEL:.0%} intervals from each method's backtest errors."
        ),
        "",
        (
            "WAPE: lower is better. Bias: positive means over-forecasting. "
            f"Coverage: should be close to {INTERVAL_LEVEL:.0%}. "
            "Width: interval width / mean demand."
        ),
        "",
    ]
    for role, title in (
        ("validation", "Validation (mean of 3 folds)"),
        ("test", "Test"),
    ):
        lines += [
            f"## {title}",
            "",
            "| Method | Horizon | WAPE | Bias | Coverage | Width |",
            "|---|---|---|---|---|---|",
        ]
        for r in summary_table(rows, role).itertuples():
            lines.append(
                f"| {r.method} | {r.horizon} d | {pct(r.wape)} | {r.bias:+.1%} "
                f"| {pct(r.coverage)} | {r.width:.2f} |"
            )
        lines.append("")
    test = pd.DataFrame(
        [r for r in rows if r["role"] == "test" and r["group"] != "all"]
    )
    lines += [
        "## Test WAPE by category",
        "",
        "| Method | Horizon | " + " | ".join(sorted(test["group"].unique())) + " |",
        "|---|---|" + "---|" * test["group"].nunique(),
    ]
    for (method, horizon), g in test.groupby(["method", "horizon"]):
        values = g.set_index("group")["wape"].sort_index()
        lines.append(
            f"| {method} | {horizon} d | " + " | ".join(pct(v) for v in values) + " |"
        )
    path = RESULTS / "baselines.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    client = bq.make_client()
    matrix = DemandMatrix.from_long(bq.load_sales(client))
    rows, forecasts = evaluate(matrix)
    meta = {
        "run_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "series": len(matrix.series),
        "folds": [
            {"name": f.name, "role": f.role, "origin": f.origin.isoformat()}
            for f in FOLDS
        ],
        "horizons": list(HORIZONS),
        "interval_level": INTERVAL_LEVEL,
    }
    report = write_report(rows, meta)
    print(report.read_text(encoding="utf-8"))
    if not args.no_write:
        table = bq.write_table(
            client,
            forecasts,
            "baseline_forecasts",
            "Baseline forecasts with 90% intervals, one row per fold x method x series x day. "
            "Written by evals/forecast/run_baselines.py.",
        )
        print(f"Wrote {len(forecasts):,} rows to {table}")


if __name__ == "__main__":
    main()
