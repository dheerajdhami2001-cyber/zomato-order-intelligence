# Delivery-time estimate · 1.0.0

## Intended use

Lasso estimates delivery minutes at checkout. Use a time range in customer messages and reserve live dispatch decisions for staff.

## Data and evaluation

Both figures and segment checks use 2,392 held-out orders. Training used 9,568 synthetic orders from January through April 2026 in five cities, stratified by cancellation. Test RMSE 5.579 minutes. Mean absolute error 4.145 minutes.

| City      |   Orders |   RMSE |    MAE |
|:----------|---------:|-------:|-------:|
| Bengaluru |      518 | 5.2816 | 4.0977 |
| Delhi     |      450 | 5.4817 | 4.0315 |
| Hyderabad |      426 | 5.4273 | 3.8618 |
| Mumbai    |      525 | 5.4275 | 4.0886 |
| Pune      |      473 | 6.2491 | 4.6227 |

## Limits and safeguards

A missing distance forces a training-median estimate, which can badly understate a long journey. The model assumes a live rider workload and a historical restaurant average. It cannot anticipate local traffic disruptions. Compare errors by city and never use estimates to penalise a rider.
