# Served forecasts: totals over 7 and 28 days

Method moving_average_28d, interval level 99% chosen on the validation folds to cover 90% of real totals. 1200 store series, 600 warehouse series.

Validation coverage by level: 90% -> 83.4%, 92% -> 84.8%, 94% -> 86.1%, 96% -> 88.1%, 98% -> 89.7%, 99% -> 90.5%

| Fold | Series | Total over | WAPE | Coverage |
|---|---|---|---|---|
| val_1 | store | 7d | 35.1% | 93.7% |
| val_1 | store | 28d | 27.8% | 88.0% |
| val_1 | warehouse | 7d | 27.6% | 92.5% |
| val_1 | warehouse | 28d | 22.9% | 86.3% |
| val_2 | store | 7d | 40.8% | 92.8% |
| val_2 | store | 28d | 33.8% | 88.6% |
| val_2 | warehouse | 7d | 33.0% | 92.5% |
| val_2 | warehouse | 28d | 28.3% | 87.0% |
| val_3 | store | 7d | 35.3% | 93.8% |
| val_3 | store | 28d | 27.6% | 87.9% |
| val_3 | warehouse | 7d | 28.1% | 94.0% |
| val_3 | warehouse | 28d | 22.2% | 88.2% |
| test | store | 7d | 41.8% | 93.5% |
| test | store | 28d | 33.3% | 87.8% |
| test | warehouse | 7d | 33.6% | 93.5% |
| test | warehouse | 28d | 27.7% | 88.8% |
