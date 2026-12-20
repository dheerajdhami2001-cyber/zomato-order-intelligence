# Cancellation risk · 1.0.0

## Intended use

XGBoost prioritises optional order confirmations. A flag does not authorise refusal or cancellation.

## Data and evaluation

The dataset covers five cities from January to April 2026. The split preserved the cancellation rate across 9,568 synthetic training orders and 2,392 test orders. At the fixed score cutoff of 0.57, test average precision is 0.3426, recall 63.06% and precision 21.48%. The assumed cost is INR 5,179.77 per 1,000 orders.

| City      |   Orders |   Positives |   Selection |     TPR |     FPR |   Precision |      AP |
|:----------|---------:|------------:|------------:|--------:|--------:|------------:|--------:|
| Bengaluru |      518 |          33 |     0.19112 | 0.60606 | 0.16289 |     0.20202 | 0.21585 |
| Delhi     |      450 |          25 |     0.18    | 0.64    | 0.15294 |     0.19753 | 0.44168 |
| Hyderabad |      426 |          29 |     0.1784  | 0.65517 | 0.14358 |     0.25    | 0.33808 |
| Mumbai    |      525 |          29 |     0.22286 | 0.68966 | 0.19556 |     0.17094 | 0.36523 |
| Pune      |      473 |          41 |     0.18605 | 0.58537 | 0.14815 |     0.27273 | 0.44044 |

## Limits and safeguards

At the same cutoff of 0.57, the model flagged 17.84% of orders in Hyderabad and 22.29% in Mumbai. The difference in selection rates (demographic parity gap) was 0.0445. The difference between the highest and lowest recall (equal opportunity gap) was 0.1043. The ratio of the lowest to highest selection rate was **0.8005**, just above the 0.80 review threshold. With only 25 to 41 cancellations per city, one extra correct flag can move recall by as much as 4.0 percentage points. Review false alarms and missed cancellations in each city over a longer period before changing the cutoff. That takes more staff time but reduces the risk of acting on a noisy result.

Class weighting helps find cancellations but can distort the probability scale. A score of 0.70 does not establish a 70% chance of cancellation. Allow customers to decline contact and monitor repeated false alarms. Future policies and refund behaviour may differ from the synthetic generator.
