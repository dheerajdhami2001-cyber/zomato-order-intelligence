# Serving and responsible use

## Release decision

Test RMSE 5.579 minutes. Mean absolute error 4.145 minutes. At the fixed score cutoff of 0.57, test average precision is 0.3426, recall 63.06% and precision 21.48%. The assumed cost is INR 5,179.77 per 1,000 orders.

The service accepts checkout fields and calls the two saved pipelines. The first step fixes restaurant frequency counts, so scoring a single order uses the same definitions as offline scoring. The release checks and example requests are recorded in docs/verification_log.md. Passing these checks on synthetic orders does not establish readiness for real customers.

## Drift relative to the training split

The numeric comparisons exclude missing values. Quantile edges come from training, duplicate cuts are removed and the outer bins include new extremes. An empty bin receives a share of 0.0001. PSI sums (actual share − reference share) × ln(actual share / reference share). A single promotion bin cannot capture shifts in the proportion using offers, so the KS statistic is worth checking separately. Missing weather is a fourth category with 193 training and 46 test rows. The other categories are clear, rain and heavy rain.

### Unchanged test set

| Variable        | Use                 |   Bins | KS       | p-value   |          PSI | Decision   |
|:----------------|:--------------------|-------:|:---------|:----------|-------------:|:-----------|
| items           | input               |      6 | 0.008048 | 0.99962   | 0.0007437919 | no drift   |
| order_value_inr | input               |     10 | 0.013273 | 0.88611   | 0.001676477  | no drift   |
| distance_km     | input               |     10 | 0.014177 | 0.84707   | 0.003085176  | no drift   |
| prep_time_min   | not a model feature |     10 | 0.014361 | 0.83238   | 0.002971268  | no drift   |
| rider_load      | input               |      5 | 0.004769 | 1         | 0.0008990022 | no drift   |
| promo_used      | input               |      1 | 0.008048 | 0.99962   | 0            | no drift   |
| weather         | input               |      4 | —        | —         | 0.0006816979 | no drift   |

### Simulated shift

Every known distance increases by 4 km. Sampling from all other weather categories, including missing values, reassigns 414 orders with seed 42. Heavy rain rises from 184 to 598.

| Variable        | Use                 |   Bins | KS       | p-value     |          PSI | Decision          |
|:----------------|:--------------------|-------:|:---------|:------------|-------------:|:------------------|
| items           | input               |      6 | 0.008048 | 0.99962     | 0.0007437919 | no drift          |
| order_value_inr | input               |     10 | 0.013273 | 0.88611     | 0.001676477  | no drift          |
| distance_km     | input               |     10 | 0.617845 | 3.4091e-321 | 4.894525     | significant drift |
| prep_time_min   | not a model feature |     10 | 0.014361 | 0.83238     | 0.002971268  | no drift          |
| rider_load      | input               |      5 | 0.004769 | 1           | 0.0008990022 | no drift          |
| promo_used      | input               |      1 | 0.008048 | 0.99962     | 0            | no drift          |
| weather         | input               |      4 | —        | —           | 0.2325588    | significant drift |

PSI below 0.10 means no drift, 0.10 through 0.20 calls for monitoring, and above 0.20 indicates significant drift.

### Retraining rule

If PSI stays above 0.20 in two consecutive weekly windows, check collection errors and measure performance once labels arrive. Retrain on recent validated data when performance falls below a release gate, and deploy only after the replacement passes the same quality and fairness review.

## City-level cancellation checks

Selection is the share flagged. TPR is the share of cancellations found, FPR the share of completed orders flagged, and precision the share of flags that cancelled. AP is average precision.

| City      |   Orders |   Positives |   Selection |      TPR |      FPR |   Precision |       AP |
|:----------|---------:|------------:|------------:|---------:|---------:|------------:|---------:|
| Bengaluru |      518 |          33 |    0.19112  | 0.606061 | 0.162887 |    0.20202  | 0.215848 |
| Delhi     |      450 |          25 |    0.18     | 0.64     | 0.152941 |    0.197531 | 0.441678 |
| Hyderabad |      426 |          29 |    0.178404 | 0.655172 | 0.143577 |    0.25     | 0.338082 |
| Mumbai    |      525 |          29 |    0.222857 | 0.689655 | 0.195565 |    0.17094  | 0.365229 |
| Pune      |      473 |          41 |    0.186047 | 0.585366 | 0.148148 |    0.272727 | 0.440436 |

At 0.57, the demographic parity difference is **0.0445** and the equal opportunity difference is **0.1043**. The lowest selection rate is in Hyderabad and the highest in Mumbai. Their ratio is **0.8005**, which does not trigger the 0.80 review rule. Each city contributes only 25 to 41 cancellations, so a handful of cases can change recall substantially. Review missed cases across cities and collect more examples in the least represented groups before recalibrating. This takes longer and uses review capacity, but limits overreaction to a noisy split.

## Contact policy

| Risk score         | Action                         |   Orders |   Per 1,000 |   Missed |   False alerts |   INR per 1,000 |
|:-------------------|:-------------------------------|---------:|------------:|---------:|---------------:|----------------:|
| Below 0.57         | No action                      |     1931 |   807.2742  |       58 |              0 |       2909.699  |
| 0.57 to below 0.72 | Proactive confirmation message |      256 |   107.0234  |        0 |            222 |       1392.14   |
| 0.72 and above     | Human support call             |      205 |    85.70234 |        0 |            140 |        877.9264 |

The first cutoff minimises training out-of-fold cost. The call cutoff is the first higher threshold reaching 30% precision in that same sweep, a proposed limit on staff workload. Volumes use held-out frequencies. The cost proxy assigns INR 120 per missed event and INR 15 per false flag in either contact band. Separate message and staffing prices were unavailable. An agent checks the order before taking action. No score automatically cancels an order.

## Privacy review

This table treats the synthetic columns as if they appeared in an operational system. Unique lookup keys receive conservative treatment. A policy document ID identifies public text, not a customer.

| File              | Column or key       | Classification    | Reason                                                  |
|:------------------|:--------------------|:------------------|:--------------------------------------------------------|
| orders.csv        | order_id            | Direct identifier | Unique lookup key for a person, business or record.     |
| orders.csv        | customer_id         | Direct identifier | Unique lookup key for a person, business or record.     |
| orders.csv        | restaurant_id       | Direct identifier | Unique lookup key for a person, business or record.     |
| orders.csv        | order_ts            | Quasi-identifier  | Can help link records in combination with other fields. |
| orders.csv        | city                | Quasi-identifier  | Can help link records in combination with other fields. |
| orders.csv        | items               | Quasi-identifier  | Can help link records in combination with other fields. |
| orders.csv        | order_value_inr     | Quasi-identifier  | Can help link records in combination with other fields. |
| orders.csv        | distance_km         | Quasi-identifier  | Can help link records in combination with other fields. |
| orders.csv        | prep_time_min       | Quasi-identifier  | Can help link records in combination with other fields. |
| orders.csv        | rider_load          | Quasi-identifier  | Can help link records in combination with other fields. |
| orders.csv        | weather             | Quasi-identifier  | Can help link records in combination with other fields. |
| orders.csv        | payment_mode        | Quasi-identifier  | Can help link records in combination with other fields. |
| orders.csv        | promo_used          | Non-identifying   | Synthetic category, outcome or public policy content.   |
| orders.csv        | delivery_time_min   | Quasi-identifier  | Can help link records in combination with other fields. |
| orders.csv        | cancelled           | Non-identifying   | Synthetic category, outcome or public policy content.   |
| orders.csv        | refund_issued       | Non-identifying   | Synthetic category, outcome or public policy content.   |
| customers.csv     | customer_id         | Direct identifier | Unique lookup key for a person, business or record.     |
| customers.csv     | city                | Quasi-identifier  | Can help link records in combination with other fields. |
| customers.csv     | monthly_orders      | Quasi-identifier  | Can help link records in combination with other fields. |
| customers.csv     | avg_order_value_inr | Quasi-identifier  | Can help link records in combination with other fields. |
| customers.csv     | promo_share         | Quasi-identifier  | Can help link records in combination with other fields. |
| customers.csv     | late_night_share    | Quasi-identifier  | Can help link records in combination with other fields. |
| restaurants.csv   | restaurant_id       | Direct identifier | Unique lookup key for a person, business or record.     |
| restaurants.csv   | cuisine             | Quasi-identifier  | Can help link records in combination with other fields. |
| restaurants.csv   | rating              | Quasi-identifier  | Can help link records in combination with other fields. |
| restaurants.csv   | avg_prep_min        | Quasi-identifier  | Can help link records in combination with other fields. |
| restaurants.csv   | price_tier          | Quasi-identifier  | Can help link records in combination with other fields. |
| tickets.csv       | ticket_id           | Direct identifier | Unique lookup key for a person, business or record.     |
| tickets.csv       | text                | Direct identifier | Free text could include names or contact details.       |
| tickets.csv       | category            | Non-identifying   | Synthetic category, outcome or public policy content.   |
| interactions.csv  | user_id             | Direct identifier | Unique lookup key for a person, business or record.     |
| interactions.csv  | restaurant_id       | Direct identifier | Unique lookup key for a person, business or record.     |
| interactions.csv  | rating              | Quasi-identifier  | Can help link records in combination with other fields. |
| anomaly_truth.csv | order_id            | Direct identifier | Unique lookup key for a person, business or record.     |
| help_center.json  | doc_id              | Non-identifying   | Synthetic category, outcome or public policy content.   |
| help_center.json  | text                | Non-identifying   | Synthetic category, outcome or public policy content.   |
| golden_set.json   | expected_doc_id     | Non-identifying   | Synthetic category, outcome or public policy content.   |
| golden_set.json   | question            | Non-identifying   | Synthetic category, outcome or public policy content.   |

Pseudonymisation replaces identity fields with substitutes that can still be linked with additional information. Anonymisation removes the realistic ability to link a record back to an individual. The prediction logs omit customer, order and restaurant IDs because aggregate counts and latency checks do not need them. Restrict access even to these logs because exact timestamps can sometimes be linked to external events.
