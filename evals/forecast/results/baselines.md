# Baselines

Run 2026-12-10T17:21:41+00:00, 1200 series (store x item), 90% intervals from each method's backtest errors.

WAPE: lower is better. Bias: positive means over-forecasting. Coverage: should be close to 90%. Width: interval width / mean demand.

## Validation (mean of 3 folds)

| Method | Horizon | WAPE | Bias | Coverage | Width |
|---|---|---|---|---|---|
| moving_average | 7 d | 75.6% | +0.1% | 83.6% | 2.70 |
| moving_average | 28 d | 77.2% | +0.6% | 83.1% | 2.71 |
| seasonal_naive | 7 d | 90.6% | +4.1% | 90.8% | 2.88 |
| seasonal_naive | 28 d | 92.7% | +4.6% | 90.4% | 2.89 |

## Test

| Method | Horizon | WAPE | Bias | Coverage | Width |
|---|---|---|---|---|---|
| moving_average | 7 d | 87.2% | +4.7% | 85.6% | 3.00 |
| moving_average | 28 d | 86.7% | +4.2% | 86.0% | 2.99 |
| seasonal_naive | 7 d | 102.2% | +1.9% | 90.9% | 3.12 |
| seasonal_naive | 28 d | 103.5% | +1.4% | 91.0% | 3.11 |

## Test WAPE by category

| Method | Horizon | FOODS | HOBBIES | HOUSEHOLD |
|---|---|---|---|---|
| moving_average | 7 d | 85.3% | 92.6% | 89.3% |
| moving_average | 28 d | 83.2% | 95.8% | 91.5% |
| seasonal_naive | 7 d | 97.1% | 116.7% | 108.0% |
| seasonal_naive | 28 d | 97.2% | 122.1% | 111.2% |
