"""Score the global LightGBM model on every fold, against the baselines and ARIMA_PLUS.

Usage:
    uv run python -m evals.forecast.run_gbm

Reads live.sales, live.calendar and live.prices up to the cutoff as forecast-rw, trains one
point model and two quantile models per fold on this machine (no BigQuery ML cost), and
writes evals/forecast/results/gbm.{json,md}. ARIMA_PLUS rows are read from results/arima.json.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import pandas as pd

from distributeur.forecast import bq, gbm
from distributeur.forecast.baselines import METHODS, forecast
from distributeur.forecast.protocol import FOLDS, DemandMatrix
from evals.forecast.run_arima import pct, score_groups

HERE = Path(__file__).parent
RESULTS = HERE / "results"
METHOD = "lightgbm_global"


def main() -> None:
    client = bq.make_client()
    matrix = DemandMatrix.from_long(bq.load_sales(client))
    inputs = gbm.Inputs.build(matrix, bq.load_calendar(client), bq.load_prices(client))
    rows, timings = [], {}
    for fold in FOLDS:
        start = time.time()
        fc = gbm.forecast(inputs, matrix.day_index(fold.origin))
        timings[fold.name] = round(time.time() - start, 1)
        print(f"{fold.name}: trained in {timings[fold.name]:.0f} s", flush=True)
        actual = matrix.actuals(fold)
        extra = {"fold": fold.name, "role": fold.role}
        rows += score_groups(
            matrix, actual, fc.point, fc.lower, fc.upper, extra | {"method": METHOD}
        )
        for name, method in METHODS.items():
            base = forecast(method, matrix.history(fold))
            rows += score_groups(
                matrix,
                actual,
                base.point,
                base.lower,
                base.upper,
                extra | {"method": name},
            )
    arima_file = RESULTS / "arima.json"
    if arima_file.exists():
        arima_rows = json.loads(arima_file.read_text(encoding="utf-8"))["rows"]
        rows += [r for r in arima_rows if r["method"] == "arima_plus"]
    meta = {
        "run_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "params": gbm.PARAMS,
        "rounds": gbm.NUM_ROUNDS,
        "train_origins": gbm.TRAIN_ORIGINS,
        "origin_step_days": gbm.ORIGIN_STEP,
        "seconds_per_fold": timings,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "gbm.json").write_text(
        json.dumps({"meta": meta, "rows": rows}, indent=2, default=str),
        encoding="utf-8",
    )
    print(write_report(rows, meta).read_text(encoding="utf-8"))


def write_report(rows: list[dict], meta: dict) -> Path:
    frame = pd.DataFrame(rows)
    lines = [
        "# Global LightGBM against the baselines and ARIMA_PLUS",
        "",
        (
            f"Run {meta['run_at']}: one point model (Tweedie) and two quantile models (5% and "
            f"95%) per fold, {meta['train_origins']} training origins every "
            f"{meta['origin_step_days']} days. Training time per fold (3 models): "
            + ", ".join(f"{k} {v:.0f} s" for k, v in meta["seconds_per_fold"].items())
            + "."
        ),
        "",
    ]
    overall = frame[frame["group"] == "all"]
    for title, part in (
        ("Validation (mean of 3 folds)", overall[overall["role"] == "validation"]),
        ("Test", overall[overall["role"] == "test"]),
    ):
        table = (
            part.groupby(["method", "horizon"])[["wape", "bias", "coverage", "width"]]
            .mean()
            .reset_index()
        )
        lines += [
            f"## {title}",
            "",
            "| Method | Horizon | WAPE | Bias | Coverage | Width |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {r.method} | {r.horizon} d | {pct(r.wape)} | {r.bias:+.1%} | "
            f"{pct(r.coverage)} | {r.width:.2f} |"
            for r in table.itertuples()
        ]
        lines.append("")
    for role in ("validation", "test"):
        part = frame[(frame["role"] == role) & (frame["horizon"] == 28)]
        pivot = part.groupby(["group", "method"])["wape"].mean().unstack()
        order = [g for g in pivot.index if g != "all"]
        methods = list(pivot.columns)
        lines += [
            f"## WAPE at 28 days by group ({role})",
            "",
            "| Group | " + " | ".join(methods) + f" | {METHOD} vs moving average |",
            "|---|" + "---|" * (len(methods) + 1),
        ]
        for g in order:
            gain = pivot.loc[g, METHOD] - pivot.loc[g, "moving_average"]
            lines.append(
                f"| {g} | "
                + " | ".join(pct(pivot.loc[g, m]) for m in methods)
                + f" | {gain * 100:+.1f} pts |"
            )
        lines.append("")
    path = RESULTS / "gbm.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":
    main()
