# ARIMA_PLUS against the baselines

Run 2026-12-10T16:41:52+00:00, folds val_1, val_2, val_3, test. Bytes billed: 2.52 GB, at most $0.72 ($0.014 at the query rate).

## Validation (mean of folds)

| Method | Horizon | WAPE | Bias | Coverage | Width |
|---|---|---|---|---|---|
| arima_plus | 7 d | 74.7% | -5.7% | 77.0% | 1.72 |
| arima_plus | 28 d | 80.3% | -5.3% | 77.3% | 1.88 |
| moving_average | 7 d | 74.6% | -1.5% | 84.9% | 2.71 |
| moving_average | 28 d | 77.4% | -0.4% | 84.2% | 2.74 |
| seasonal_naive | 7 d | 87.0% | -2.3% | 91.6% | 2.85 |
| seasonal_naive | 28 d | 91.6% | -1.2% | 91.2% | 2.89 |

## Test

| Method | Horizon | WAPE | Bias | Coverage | Width |
|---|---|---|---|---|---|
| arima_plus | 7 d | 77.2% | -4.1% | 76.6% | 1.81 |
| arima_plus | 28 d | 78.5% | -8.6% | 76.2% | 1.87 |
| moving_average | 7 d | 79.8% | +4.0% | 84.2% | 2.86 |
| moving_average | 28 d | 80.5% | -0.7% | 83.1% | 2.73 |
| seasonal_naive | 7 d | 91.8% | +2.1% | 91.3% | 3.02 |
| seasonal_naive | 28 d | 91.6% | -2.5% | 90.6% | 2.88 |

## WAPE at 28 days by group (validation)

| Group | arima_plus | moving_average | seasonal_naive | ARIMA vs moving average |
|---|---|---|---|---|
| FOODS | 74.6% | 70.9% | 83.2% | +3.7 pts |
| HOBBIES | 95.0% | 96.6% | 118.3% | -1.5 pts |
| HOUSEHOLD | 91.1% | 88.6% | 104.7% | +2.5 pts |
| low_volume | 190.3% | 192.7% | 187.0% | -2.3 pts |
| mid_volume | 116.6% | 114.4% | 132.4% | +2.1 pts |
| high_volume | 67.0% | 63.7% | 78.2% | +3.3 pts |

## WAPE at 28 days by group (test)

| Group | arima_plus | moving_average | seasonal_naive | ARIMA vs moving average |
|---|---|---|---|---|
| FOODS | 72.4% | 75.2% | 83.7% | -2.9 pts |
| HOBBIES | 97.5% | 96.9% | 121.0% | +0.6 pts |
| HOUSEHOLD | 89.0% | 89.9% | 102.6% | -0.9 pts |
| low_volume | 142.0% | 154.5% | 165.7% | -12.5 pts |
| mid_volume | 106.6% | 105.2% | 125.4% | +1.4 pts |
| high_volume | 66.9% | 68.7% | 78.0% | -1.9 pts |

