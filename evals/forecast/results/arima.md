# ARIMA_PLUS against the baselines

Run 2026-12-10T17:42:20+00:00, folds val_1, val_2, val_3, test. Bytes billed: 3.09 GB, at most $0.88 ($0.018 at the query rate).

## Validation (mean of folds)

| Method | Horizon | WAPE | Bias | Coverage | Width |
|---|---|---|---|---|---|
| arima_plus | 7 d | 74.6% | -4.7% | 78.3% | 1.78 |
| arima_plus | 28 d | 77.2% | -5.3% | 79.5% | 1.94 |
| moving_average | 7 d | 75.6% | +0.1% | 83.6% | 2.70 |
| moving_average | 28 d | 77.2% | +0.6% | 83.1% | 2.71 |
| seasonal_naive | 7 d | 90.6% | +4.1% | 90.8% | 2.88 |
| seasonal_naive | 28 d | 92.7% | +4.6% | 90.4% | 2.89 |

## Test

| Method | Horizon | WAPE | Bias | Coverage | Width |
|---|---|---|---|---|---|
| arima_plus | 7 d | 84.8% | -0.1% | 77.9% | 1.95 |
| arima_plus | 28 d | 86.4% | -1.4% | 78.9% | 2.07 |
| moving_average | 7 d | 87.2% | +4.7% | 85.6% | 3.00 |
| moving_average | 28 d | 86.7% | +4.2% | 86.0% | 2.99 |
| seasonal_naive | 7 d | 102.2% | +1.9% | 90.9% | 3.12 |
| seasonal_naive | 28 d | 103.5% | +1.4% | 91.0% | 3.11 |

## WAPE at 28 days by group (validation)

| Group | arima_plus | moving_average | seasonal_naive | ARIMA vs moving average |
|---|---|---|---|---|
| FOODS | 71.3% | 71.0% | 85.6% | +0.3 pts |
| HOBBIES | 93.5% | 96.4% | 115.8% | -2.9 pts |
| HOUSEHOLD | 87.0% | 86.4% | 102.8% | +0.6 pts |
| low_volume | 187.0% | 204.6% | 209.4% | -17.6 pts |
| mid_volume | 112.8% | 113.1% | 131.8% | -0.3 pts |
| high_volume | 64.6% | 63.8% | 79.2% | +0.8 pts |

## WAPE at 28 days by group (test)

| Group | arima_plus | moving_average | seasonal_naive | ARIMA vs moving average |
|---|---|---|---|---|
| FOODS | 83.0% | 83.2% | 97.2% | -0.2 pts |
| HOBBIES | 92.0% | 95.8% | 122.1% | -3.8 pts |
| HOUSEHOLD | 93.6% | 91.5% | 111.2% | +2.1 pts |
| low_volume | 235.6% | 257.7% | 240.5% | -22.1 pts |
| mid_volume | 125.2% | 132.3% | 146.0% | -7.1 pts |
| high_volume | 71.3% | 69.1% | 88.2% | +2.2 pts |

