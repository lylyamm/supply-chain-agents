# Forecast evaluation notes

## Protocol

- **Series**: 1,200 (4 California stores x 300 products), daily units from `live.sales` up to the replay cutoff, 2016-01-01 (see [Live replay](#live-replay-monitoring-and-retraining)). Days before a product's first sale in a store count as 0.
- **Time-based folds** (`distributeur/forecast/protocol.py`). A model sees every day up to its origin and nothing after; it is scored on the next 28 days.

  | Fold | Role | Origin (last day seen) | Scored on |
  |---|---|---|---|
  | val_1 | validation | 2015-09-11 | 2015-09-12 to 2015-10-09 |
  | val_2 | validation | 2015-10-09 | 2015-10-10 to 2015-11-06 |
  | val_3 | validation | 2015-11-06 | 2015-11-07 to 2015-12-04 |
  | test | test | 2015-12-04 | 2015-12-05 to 2016-01-01 |

  The test month ends on the cutoff: everything after it is the future of the replay, used for monitoring, not for evaluation.

  Methods and settings are chosen on the validation folds only. The test fold is reported, never tuned on.
- **Horizons**: 7 days (first week) and 28 days, read from the same 28-day forecast.
- **Metrics** (`distributeur/forecast/metrics.py`), pooled over all series and days:
  - WAPE = sum |actual - forecast| / sum actual. Defined despite the 57% of zero days, and weighted by volume.
  - Bias = sum (forecast - actual) / sum actual.
  - Coverage of the 90% interval (target about 90%), and its width relative to mean demand.

## Baselines

`uv run python -m evals.forecast.run_baselines` (about 1 minute, reads 65 MB). Results: [results/baselines.md](results/baselines.md); forecasts with intervals in `forecast.baseline_forecasts`.

- **Seasonal naive**: each day repeats the same weekday of the last week.
- **Moving average**: the mean of the last 28 days, flat.
- **Intervals**: each method is backtested inside the history (6 pseudo-origins, 168 days), and the 5% and 95% quantiles of each series' errors are added to its forecast.

| Test | WAPE 7 d | WAPE 28 d | Coverage 28 d |
|---|---|---|---|
| Moving average | 87.2% | **86.7%** | 86.0% |
| Seasonal naive | 102.2% | 103.5% | 91.0% |

**What to beat**: the moving average, 86.7% WAPE at 28 days on the test fold (77.2% on validation). December is harder than the autumn months (the stores sell almost nothing on 25 December: 2 units in total).

## Findings

- The moving average beats the seasonal naive by 15 to 17 points at both horizons, on every fold. At store x item level, most series sell 0 to 3 units a day: one week of history is mostly noise, and averaging 28 days removes it.
- The moving average's 90% intervals cover only 83 to 86% of actual days. Errors have heavy tails (promotions, events, launches), and quantiles from 168 days miss some of them. The seasonal naive's intervals are wider and cover about 91%.
- HOBBIES is the hardest category (WAPE 96% on the test month for the moving average, against 83% for FOODS): lower volumes, more intermittent.
- Bias stays within a few percent: the baselines are noisy but not systematically high or low.

## ARIMA_PLUS (BigQuery ML)

`uv run python -m evals.forecast.run_arima` (about 1 minute of training per fold). Results: [results/arima.md](results/arima.md); forecasts in `forecast.arima_forecasts`, models `forecast.arima_item_store_<fold>`.

One model per fold, one series per store x item (1,200), auto-ARIMA with US holidays, spike and step-change cleaning, trained on the full history up to the origin. Every statement runs with a byte cap.

| WAPE at 28 days | Validation (mean of 3) | Test |
|---|---|---|
| ARIMA_PLUS | 77.2% | 86.4% |
| Moving average | 77.2% | 86.7% |
| Seasonal naive | 92.7% | 103.5% |

- **It beats the seasonal naive** on every fold, at both horizons, by 15 to 17 points.
- **It ties with the moving average on validation** at 28 days (77.2% for both) and is 1 point better at 7 days (74.6% against 75.6%). On the test month it is 0.3 points better at 28 days. A tie does not justify a heavier model: the moving average stays the method served to the agents.
- **Where it wins**: low and mid-volume series (-18 and -7 points on the test month) and HOBBIES (-3 to -4 points). **Where it loses**: high-volume series and HOUSEHOLD (+1 to +2 points), where the flat 28-day mean is hard to beat at this level of noise.
- **It under-forecasts on validation** (bias about -5%) and its 90% intervals are too narrow (coverage 78 to 80%). For stock decisions, both point towards stock-outs.
- **Cost**: two runs so far. The first protocol (test month in May 2016, before the replay) billed 3.4 GB; this one billed 3.1 GB (about 0.7 GB per model), $0.02 at the query rate and at most $0.88 at BigQuery ML's model-creation rate, within the 1 EUR budget per run. No variant was tuned.

## Served forecasts and the forecasting agent

`uv run python -m evals.forecast.build_production` writes `forecast.production_forecasts`; results in [results/production.md](results/production.md).

- **Method**: the 28-day moving average, chosen on validation.
- **Totals, not days**: the agent is asked "how many next week", so the forecast and its interval are for the total over h days (h = 1 to 28). Summing daily bounds would give far too wide an interval.
- **Interval**: the method is replayed at each of the last 168 days of history; quantiles of the errors on h-day totals give the interval. The level was calibrated on the validation months to reach 90% coverage of real totals: the nominal level needed is 99% (90% nominal covered only 82%, the error tails are heavy). It is stored in `forecast.calibration`, and the test-month WAPE per series type and horizon in `forecast.calibration_reference`, the reference for monitoring.
- **Warehouses**: 600 extra series, the summed demand of the stores each warehouse serves, with their own errors and interval.

| Test month | WAPE 7-day total | Coverage | WAPE 28-day total | Coverage |
|---|---|---|---|---|
| Stores | 45.6% | 92.4% | 32.8% | 89.1% |
| Warehouses | 36.5% | 92.2% | 26.5% | 85.2% |

End-to-end check (`distributeur/forecast_agent/ask.py`, gemini-3.8-flash), with the clock at the cutoff: "Combien va-t-on vendre de FOODS_3_282 à CA_1 la semaine prochaine ?" returns about 131 units (20 to 231) for 2 to 8 January 2016. The replay later revealed 190 units sold that week: inside the interval, 45% above the point forecast. "Today" in the agent's instructions is the `trained_through` date of the served forecasts, so it moves with the replay.

## Live replay: monitoring and retraining

`simulation/replay.py` turns the data into a running system. The agents see the `live` dataset, which holds the sales up to a clock (`live.clock`); the rest of M5 (2016-01-02 to 2016-05-22, 142 days) is the future, readable only by the replay's own service account (`replay-rw`).

- `--reset` rebuilds `live` up to the cutoff (2016-01-01) and publishes forecasts as of that day.
- `--advance N` reveals the next N days (sales, then the prices of the weeks reached) and logs each step in `live.ingestion_log`.
- Every 7 days after the cutoff, the weekly cycle runs as `forecast-rw`, in this order:
  1. **Monitoring** (`distributeur/forecast/monitoring.py`): the 7 and 28-day forecasts issued 7 and 28 days earlier (kept in `forecast.forecast_history`) are scored against the sales now revealed, overall, per series type and per category. Results and alerts go to `forecast.monitoring`. Alerts: coverage under 80%, bias beyond +/-15%, WAPE more than 25% above the test-month reference, stale or missing sales.
  2. **Retraining** (`distributeur/forecast/refresh.py`): the moving average is refitted on all sales up to the clock and the forecasts are republished, with the calibrated interval level. For a moving average, retraining is cheap and runs every week; recalibrating the interval is a separate step (`build_production`), to run when monitoring shows coverage drifting.

First five weeks after the cutoff (7-day totals, stores and warehouses together):

| Cycle | WAPE | Bias | Coverage |
|---|---|---|---|
| 2016-01-08 | 36% | -11% | 94% |
| 2016-01-15 | 31% | -8% | 95% |
| 2016-01-22 | 31% | -7% | 96% |
| 2016-01-29 | 29% | -3% | 95% |
| 2016-02-05 | 28% | -3% | 95% |

The first weeks are under-forecast (bias -11% then -8%), and the bias fades by the end of January. The 28-day window still holds the 25 December closure, which explains only a few points of it (one day in 28). The 28-day totals checked on 2016-01-29 and 2016-02-05 show the same effect (bias -12% and -10%, coverage 88 to 90%).
