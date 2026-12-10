"""Train BigQuery ML ARIMA_PLUS on each fold and score it against the baselines.

Usage:
    uv run python -m evals.forecast.run_arima                  # train the 4 fold models, score, report
    uv run python -m evals.forecast.run_arima --folds val_3    # one fold only
    uv run python -m evals.forecast.run_arima --reuse          # score existing models, no training

Runs as forecast-rw. Each statement has a byte cap (see distributeur/forecast/arima.py).
Writes evals/forecast/results/arima.{json,md} and `forecast.arima_forecasts`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from distributeur.forecast import arima, bq
from distributeur.forecast.baselines import METHODS, forecast
from distributeur.forecast.metrics import score
from distributeur.forecast.protocol import FOLDS, HORIZONS, DemandMatrix

HERE = Path(__file__).parent
RESULTS = HERE / "results"
# BigQuery on-demand price, used only to report an upper bound of the cost in the results.
# BigQuery ML model creation can be billed at a higher rate: both are shown.
USD_PER_TIB_QUERY = 6.25
USD_PER_TIB_ML = 312.5


def pct(x: float) -> str:
    return f"{x:.1%}"


def score_groups(matrix, actual, point, lower, upper, extra: dict) -> list[dict]:
    cats = matrix.series["cat_id"].to_numpy()
    volume = actual.sum(axis=1)
    # Volume terciles on the scored month: are the gains on big or small series?
    q1, q2 = np.quantile(volume, [1 / 3, 2 / 3])
    groups = {"all": np.ones(len(cats), bool)}
    groups |= {c: cats == c for c in sorted(set(cats))}
    groups |= {
        "low_volume": volume <= q1,
        "mid_volume": (volume > q1) & (volume <= q2),
        "high_volume": volume > q2,
    }
    rows = []
    for horizon in HORIZONS:
        for group, mask in groups.items():
            rows.append(
                extra
                | {"horizon": horizon, "group": group}
                | score(actual[mask], point[mask], lower[mask], upper[mask], horizon)
            )
    return rows


def model_exists(client, fold) -> bool:
    from google.api_core.exceptions import NotFound

    try:
        client.get_model(arima.model_id(fold))
        return True
    except NotFound:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folds", nargs="*", help="Fold names (default: all)")
    parser.add_argument(
        "--reuse", action="store_true", help="Do not train, reuse models"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Train only the folds that have no model yet (saves the cost of retraining)",
    )
    args = parser.parse_args()
    folds = [f for f in FOLDS if not args.folds or f.name in args.folds]

    client = bq.make_client()
    matrix = DemandMatrix.from_long(bq.load_sales(client))
    rows, jobs, frames = [], [], []
    for fold in folds:
        if args.reuse or (args.skip_existing and model_exists(client, fold)):
            print(f"Reusing {arima.model_id(fold)}")
        else:
            print(f"Training {arima.model_id(fold)} ...", flush=True)
            _, stats = arima.run(client, arima.create_model_sql(fold), "create_model")
            jobs.append({"fold": fold.name} | vars(stats))
            print(f"  {stats.seconds:.0f} s, {stats.bytes_billed / 1e6:.0f} MB billed")
        job, stats = arima.run(client, arima.forecast_sql(fold), "forecast")
        jobs.append({"fold": fold.name} | vars(stats))
        frame = job.to_dataframe()
        point, lower, upper = arima.align(frame, matrix, fold)
        actual = matrix.actuals(fold)
        missing = len(matrix.series) - frame.groupby(["store_id", "item_id"]).ngroups
        rows += score_groups(
            matrix,
            actual,
            point,
            lower,
            upper,
            {"fold": fold.name, "role": fold.role, "method": "arima_plus"},
        )
        history = matrix.history(fold)
        for name, method in METHODS.items():
            fc = forecast(method, history)
            rows += score_groups(
                matrix,
                actual,
                fc.point,
                fc.lower,
                fc.upper,
                {"fold": fold.name, "role": fold.role, "method": name},
            )
        frames.append(
            frame.assign(fold=fold.name, origin=fold.origin, missing_series=missing)
        )
        print(f"  {fold.name}: {missing} series without a forecast")

    billed = sum(j["bytes_billed"] for j in jobs)
    meta = {
        "run_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "folds": [f.name for f in folds],
        "model_options": arima.MODEL_OPTIONS,
        "jobs": jobs,
        "bytes_billed": billed,
        "cost_usd_query_rate": billed / 1024**4 * USD_PER_TIB_QUERY,
        "cost_usd_ml_rate": billed / 1024**4 * USD_PER_TIB_ML,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = "arima" if not args.folds else "arima_" + "_".join(args.folds)
    (RESULTS / f"{stem}.json").write_text(
        json.dumps({"meta": meta, "rows": rows}, indent=2, default=str),
        encoding="utf-8",
    )
    report = write_report(RESULTS / f"{stem}.md", rows, meta)
    print(report.read_text(encoding="utf-8"))
    if not args.folds:
        forecasts = pd.concat(frames, ignore_index=True)
        table = bq.write_table(
            client,
            forecasts,
            "arima_forecasts",
            "ARIMA_PLUS forecasts with 90% intervals, one row per fold x series x day. "
            "Written by evals/forecast/run_arima.py.",
        )
        print(f"Wrote {len(forecasts):,} rows to {table}")


def write_report(path: Path, rows: list[dict], meta: dict) -> Path:
    frame = pd.DataFrame(rows)
    lines = [
        "# ARIMA_PLUS against the baselines",
        "",
        (
            f"Run {meta['run_at']}, folds {', '.join(meta['folds'])}. "
            f"Bytes billed: {meta['bytes_billed'] / 1e9:.2f} GB, at most "
            f"${meta['cost_usd_ml_rate']:.2f} (${meta['cost_usd_query_rate']:.3f} at the query rate)."
        ),
        "",
    ]
    for role, title in (("validation", "Validation (mean of folds)"), ("test", "Test")):
        sub = frame[(frame["role"] == role) & (frame["group"] == "all")]
        if sub.empty:
            continue
        table = sub.groupby(["method", "horizon"])[
            ["wape", "bias", "coverage", "width"]
        ].mean()
        lines += [
            f"## {title}",
            "",
            "| Method | Horizon | WAPE | Bias | Coverage | Width |",
            "|---|---|---|---|---|---|",
        ]
        for (method, horizon), r in table.iterrows():
            lines.append(
                f"| {method} | {horizon} d | {pct(r.wape)} | {r.bias:+.1%} "
                f"| {pct(r.coverage)} | {r.width:.2f} |"
            )
        lines.append("")
    groups = [g for g in frame["group"].unique() if g != "all"]
    for role in ("validation", "test"):
        sub = frame[(frame["role"] == role) & (frame["horizon"] == 28)]
        if sub.empty:
            continue
        wide = sub.groupby(["group", "method"])["wape"].mean().unstack("method")
        methods = list(wide.columns)
        lines += [
            f"## WAPE at 28 days by group ({role})",
            "",
            "| Group | " + " | ".join(methods) + " | ARIMA vs moving average |",
            "|---|" + "---|" * (len(methods) + 1),
        ]
        for group in groups:
            r = wide.loc[group]
            gain = r["arima_plus"] - r["moving_average"]
            lines.append(
                f"| {group} | "
                + " | ".join(pct(r[m]) for m in methods)
                + f" | {gain * 100:+.1f} pts |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    main()
