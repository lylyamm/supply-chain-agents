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
