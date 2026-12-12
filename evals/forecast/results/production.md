# Served forecasts: totals over 7 and 28 days

Method lightgbm_global, interval level 99% chosen on the validation folds to cover 90% of real totals. 1200 store series, 600 warehouse series.

Validation coverage by level: 90% -> 80.6%, 92% -> 82.5%, 94% -> 84.6%, 96% -> 86.8%, 98% -> 88.9%, 99% -> 90.1%

Moving average columns: the 28-day moving average with its own errors, same level.

| Fold | Series | Total over | WAPE | Coverage | WAPE moving avg | Coverage moving avg |
|---|---|---|---|---|---|---|
| val_1 | store | 7d | 35.4% | 93.2% | 37.0% | 93.8% |
| val_1 | store | 28d | 27.8% | 86.2% | 29.0% | 87.5% |
| val_1 | warehouse | 7d | 28.2% | 94.2% | 29.8% | 93.7% |
| val_1 | warehouse | 28d | 24.2% | 87.2% | 25.4% | 85.3% |
| val_2 | store | 7d | 34.3% | 92.7% | 36.1% | 92.6% |
| val_2 | store | 28d | 25.9% | 87.5% | 28.5% | 87.7% |
| val_2 | warehouse | 7d | 26.7% | 93.0% | 28.8% | 92.5% |
| val_2 | warehouse | 28d | 21.0% | 85.2% | 23.2% | 86.8% |
| val_3 | store | 7d | 35.8% | 92.2% | 36.8% | 93.3% |
| val_3 | store | 28d | 28.6% | 88.8% | 31.0% | 87.5% |
| val_3 | warehouse | 7d | 27.1% | 92.2% | 28.5% | 93.0% |
| val_3 | warehouse | 28d | 23.0% | 89.2% | 25.7% | 85.7% |
| test | store | 7d | 42.5% | 91.9% | 45.6% | 92.4% |
| test | store | 28d | 30.0% | 89.2% | 32.8% | 89.1% |
| test | warehouse | 7d | 33.6% | 91.8% | 36.5% | 92.2% |
| test | warehouse | 28d | 25.4% | 86.0% | 26.5% | 85.2% |
