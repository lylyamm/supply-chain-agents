# Forecast evaluation notes

## Protocol

- **Series**: 1,200 (4 California stores x 300 products), daily units from `m5.sales`. Days before a product's first sale in a store count as 0.
- **Time-based folds** (`distributeur/forecast/protocol.py`). A model sees every day up to its origin and nothing after; it is scored on the next 28 days.

  | Fold | Role | Origin (last day seen) | Scored on |
  |---|---|---|---|
  | val_1 | validation | 2016-01-31 | 2016-02-01 to 2016-02-28 |
  | val_2 | validation | 2016-02-28 | 2016-02-29 to 2016-03-27 |
  | val_3 | validation | 2016-03-27 | 2016-03-28 to 2016-04-24 |
  | test | test | 2016-04-24 | 2016-04-25 to 2016-05-22 |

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
| Moving average | 79.8% | **80.5%** | 83.1% |
| Seasonal naive | 91.8% | 91.6% | 90.6% |

**What to beat**: the moving average, 80.5% WAPE at 28 days on the test fold (77.4% on validation).

## Findings

- The moving average beats the seasonal naive by about 11 points at both horizons, on every fold. At store x item level, most series sell 0 to 3 units a day: one week of history is mostly noise, and averaging 28 days removes it.
- The moving average's 90% intervals cover only 83 to 85% of actual days. Errors have heavy tails (promotions, events, launches), and quantiles from 168 days miss some of them. The seasonal naive's intervals are wider and cover about 91%.
- HOBBIES is the hardest category (WAPE 95 to 97% for the moving average, against 75% for FOODS): lower volumes, more intermittent.
- Bias stays within a few percent: the baselines are noisy but not systematically high or low.

## ARIMA_PLUS (BigQuery ML)

`uv run python -m evals.forecast.run_arima` (about 1 minute of training per fold). Results: [results/arima.md](results/arima.md); forecasts in `forecast.arima_forecasts`, models `forecast.arima_item_store_<fold>`.

One model per fold, one series per store x item (1,200), auto-ARIMA with US holidays, spike and step-change cleaning, trained on the full history up to the origin. Every statement runs with a byte cap.

| WAPE at 28 days | Validation (mean of 3) | Test |
|---|---|---|
| ARIMA_PLUS | 80.3% | **78.5%** |
| Moving average | **77.4%** | 80.5% |
| Seasonal naive | 91.6% | 91.6% |

- **It beats the seasonal naive** on every fold, at both horizons, by 11 to 14 points.
- **It does not beat the moving average on validation** (80.3% against 77.4% at 28 days, a tie at 7 days). It is better on the test month (78.5% against 80.5%), but the protocol chooses on validation, so the moving average stays the method served to the agents.
- **Where it wins**: low-volume series in the test month (-12.5 points) and HOBBIES. **Where it loses**: FOODS and high-volume series on validation (+3 to +4 points), where the flat 28-day mean is hard to beat at this level of noise.
- **It under-forecasts** (bias -5 to -9%) and its 90% intervals are too narrow (coverage 76 to 77%). For stock decisions, both point towards stock-outs.
- **Cost**: 3.4 GB billed in total, including a first trial on val_3 (about 0.8 GB per model). That is $0.02 at the query rate, and at most $0.96 if model creation is billed at BigQuery ML's higher rate, within the 1 EUR budget. No further ARIMA training was run, so no variant was tuned.
