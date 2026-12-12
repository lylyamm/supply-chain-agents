# Global LightGBM against the baselines and ARIMA_PLUS

Run 2026-12-12T19:29:54+00:00: one point model (Tweedie) and two quantile models (5% and 95%) per fold, 104 training origins every 7 days. Training time per fold (3 models): val_1 107 s, val_2 110 s, val_3 104 s, test 134 s.

## Validation (mean of 3 folds)

| Method | Horizon | WAPE | Bias | Coverage | Width |
|---|---|---|---|---|---|
| arima_plus | 7 d | 74.6% | -4.7% | 78.3% | 1.78 |
| arima_plus | 28 d | 77.2% | -5.3% | 79.5% | 1.94 |
| lightgbm_global | 7 d | 72.2% | -1.0% | 95.0% | 2.82 |
| lightgbm_global | 28 d | 74.3% | -2.3% | 94.7% | 2.85 |
| moving_average | 7 d | 75.6% | +0.1% | 83.6% | 2.70 |
| moving_average | 28 d | 77.2% | +0.6% | 83.1% | 2.71 |
| seasonal_naive | 7 d | 90.6% | +4.1% | 90.8% | 2.88 |
| seasonal_naive | 28 d | 92.7% | +4.6% | 90.4% | 2.89 |

## Test

| Method | Horizon | WAPE | Bias | Coverage | Width |
|---|---|---|---|---|---|
| arima_plus | 7 d | 84.8% | -0.1% | 77.9% | 1.95 |
| arima_plus | 28 d | 86.4% | -1.4% | 78.9% | 2.07 |
| lightgbm_global | 7 d | 83.4% | +4.4% | 94.9% | 3.09 |
| lightgbm_global | 28 d | 81.3% | -3.5% | 94.9% | 3.04 |
| moving_average | 7 d | 87.2% | +4.7% | 85.6% | 3.00 |
| moving_average | 28 d | 86.7% | +4.2% | 86.0% | 2.99 |
| seasonal_naive | 7 d | 102.2% | +1.9% | 90.9% | 3.12 |
| seasonal_naive | 28 d | 103.5% | +1.4% | 91.0% | 3.11 |

## WAPE at 28 days by group (validation)

| Group | arima_plus | lightgbm_global | moving_average | seasonal_naive | lightgbm_global vs moving average |
|---|---|---|---|---|---|
| FOODS | 71.3% | 67.8% | 71.0% | 85.6% | -3.2 pts |
| HOBBIES | 93.5% | 95.0% | 96.4% | 115.8% | -1.5 pts |
| HOUSEHOLD | 87.0% | 83.5% | 86.4% | 102.8% | -2.9 pts |
| high_volume | 64.6% | 59.9% | 63.8% | 79.2% | -3.8 pts |
| low_volume | 187.0% | 218.5% | 204.6% | 209.4% | +13.9 pts |
| mid_volume | 112.8% | 110.7% | 113.1% | 131.8% | -2.4 pts |

## WAPE at 28 days by group (test)

| Group | arima_plus | lightgbm_global | moving_average | seasonal_naive | lightgbm_global vs moving average |
|---|---|---|---|---|---|
| FOODS | 83.0% | 77.3% | 83.2% | 97.2% | -5.9 pts |
| HOBBIES | 92.0% | 92.7% | 95.8% | 122.1% | -3.1 pts |
| HOUSEHOLD | 93.6% | 86.7% | 91.5% | 111.2% | -4.8 pts |
| high_volume | 71.3% | 64.7% | 69.1% | 88.2% | -4.4 pts |
| low_volume | 235.6% | 250.4% | 257.7% | 240.5% | -7.3 pts |
| mid_volume | 125.2% | 122.8% | 132.3% | 146.0% | -9.5 pts |
