# Delivery-time estimate · 1.0.0

## Intended use

Lasso estimates delivery time at checkout. The app can show customers a range and update it when the restaurant or rider reports a delay.

## Data and evaluation

The dataset covers five cities from January to April 2026. The split preserved the cancellation rate across 9,568 synthetic training orders and 2,392 test orders. The average absolute error was 4.145 minutes. RMSE was 5.579 minutes.

| City      |   Orders |   RMSE |    MAE |
|:----------|---------:|-------:|-------:|
| Bengaluru |      518 | 5.2816 | 4.0977 |
| Delhi     |      450 | 5.4817 | 4.0315 |
| Hyderabad |      426 | 5.4273 | 3.8618 |
| Mumbai    |      525 | 5.4275 | 4.0886 |
| Pune      |      473 | 6.2491 | 4.6227 |

The highest city RMSE was 6.25 minutes in Pune. The clearest warning comes from the 91 test orders without a distance. Their RMSE was 14.18 minutes.

## Limits and safeguards

The model fills a missing distance with the training median. That can make a long journey look short. The estimate also depends on an up-to-date rider workload and the restaurant’s past preparation times. It cannot anticipate local traffic disruptions. Compare errors by city and never use estimates to penalise a rider.
