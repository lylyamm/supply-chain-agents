# Baselines

Run 2026-12-10T16:35:09+00:00, 1200 series (store x item), 90% intervals from each method's backtest errors.

WAPE: lower is better. Bias: positive means over-forecasting. Coverage: should be close to 90%. Width: interval width / mean demand.

## Validation (mean of 3 folds)

| Method | Horizon | WAPE | Bias | Coverage | Width |
|---|---|---|---|---|---|
| moving_average | 7 d | 74.6% | -1.5% | 84.9% | 2.71 |
| moving_average | 28 d | 77.4% | -0.4% | 84.2% | 2.74 |
| seasonal_naive | 7 d | 87.0% | -2.3% | 91.6% | 2.85 |
| seasonal_naive | 28 d | 91.6% | -1.2% | 91.2% | 2.89 |

## Test

| Method | Horizon | WAPE | Bias | Coverage | Width |
|---|---|---|---|---|---|
| moving_average | 7 d | 79.8% | +4.0% | 84.2% | 2.86 |
| moving_average | 28 d | 80.5% | -0.7% | 83.1% | 2.73 |
| seasonal_naive | 7 d | 91.8% | +2.1% | 91.3% | 3.02 |
| seasonal_naive | 28 d | 91.6% | -2.5% | 90.6% | 2.88 |

## Test WAPE by category

| Method | Horizon | FOODS | HOBBIES | HOUSEHOLD |
|---|---|---|---|---|
| moving_average | 7 d | 74.3% | 94.5% | 90.4% |
| moving_average | 28 d | 75.2% | 96.9% | 89.9% |
| seasonal_naive | 7 d | 83.6% | 117.4% | 104.9% |
| seasonal_naive | 28 d | 83.7% | 121.0% | 102.6% |
