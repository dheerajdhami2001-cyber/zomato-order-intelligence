# Cancellation risk · 1.0.0

## Intended use

XGBoost prioritises optional order confirmations. A flag does not authorise refusal or cancellation.

## Data and evaluation

Both figures and segment checks use 2,392 held-out orders. Training used 9,568 synthetic orders from January through April 2026 in five cities, stratified by cancellation. At the fixed score cutoff of 0.57, test average precision is 0.3426, recall 63.06% and precision 21.48%. The assumed cost is INR 5,179.77 per 1,000 orders.

| City      |   Orders |   Positives |   Selection |     TPR |     FPR |   Precision |      AP |
|:----------|---------:|------------:|------------:|--------:|--------:|------------:|--------:|
| Bengaluru |      518 |          33 |     0.19112 | 0.60606 | 0.16289 |     0.20202 | 0.21585 |
| Delhi     |      450 |          25 |     0.18    | 0.64    | 0.15294 |     0.19753 | 0.44168 |
| Hyderabad |      426 |          29 |     0.1784  | 0.65517 | 0.14358 |     0.25    | 0.33808 |
| Mumbai    |      525 |          29 |     0.22286 | 0.68966 | 0.19556 |     0.17094 | 0.36523 |
| Pune      |      473 |          41 |     0.18605 | 0.58537 | 0.14815 |     0.27273 | 0.44044 |

## Limits and safeguards

At 0.57, the demographic parity difference is **0.0445** and the equal opportunity difference is **0.1043**. The lowest selection rate is in Hyderabad and the highest in Mumbai. Their ratio is **0.8005**, which does not trigger the 0.80 review rule. Each city contributes only 25 to 41 cancellations, so a handful of cases can change recall substantially. Review missed cases across cities and collect more examples in the least represented groups before recalibrating. This takes longer and uses review capacity, but limits overreaction to a noisy split.

Class weighting helps find cancellations but can distort the probability scale. A score of 0.70 does not establish a 70% chance of cancellation. Allow customers to decline contact and monitor repeated false alarms. Future policies and refund behaviour may differ from the synthetic generator.
