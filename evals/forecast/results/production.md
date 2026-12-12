# Served forecasts: totals over 7 and 28 days

Method moving_average_28d, interval level 99% chosen on the validation folds to cover 90% of real totals. 1200 store series, 600 warehouse series.

Validation coverage by level: 90% -> 82.3%, 92% -> 84.3%, 94% -> 85.5%, 96% -> 87.4%, 98% -> 89.2%, 99% -> 90.1%

| Fold | Series | Total over | WAPE | Coverage |
|---|---|---|---|---|
| val_1 | store | 7d | 37.0% | 93.8% |
| val_1 | store | 28d | 29.0% | 87.5% |
| val_1 | warehouse | 7d | 29.8% | 93.7% |
| val_1 | warehouse | 28d | 25.4% | 85.3% |
| val_2 | store | 7d | 36.1% | 92.6% |
| val_2 | store | 28d | 28.5% | 87.7% |
| val_2 | warehouse | 7d | 28.8% | 92.5% |
| val_2 | warehouse | 28d | 23.2% | 86.8% |
| val_3 | store | 7d | 36.8% | 93.3% |
| val_3 | store | 28d | 31.0% | 87.5% |
| val_3 | warehouse | 7d | 28.5% | 93.0% |
| val_3 | warehouse | 28d | 25.7% | 85.7% |
| test | store | 7d | 45.6% | 92.4% |
| test | store | 28d | 32.8% | 89.1% |
| test | warehouse | 7d | 36.5% | 92.2% |
| test | warehouse | 28d | 26.5% | 85.2% |
