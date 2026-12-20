# Serving and responsible use

## What the checks establish

The order models passed the release checks for this synthetic dataset. The support assistant needs a separate review before it can make refund promises. It quoted the wrong cancellation rule in the [support evaluation](partD_support_assistant.md).

The average absolute error was 4.145 minutes. RMSE was 5.579 minutes. At the fixed score cutoff of 0.57, test average precision is 0.3426, recall 63.06% and precision 21.48%. The assumed cost is INR 5,179.77 per 1,000 orders.

Each saved pipeline carries the restaurant counts from training. This keeps an order’s score independent of which other orders arrive in the same request. The [verification log](../docs/verification_log.md) shows where the API matched the saved models and what happened when a training column was deliberately set to a constant.

## Would monitoring catch a change in the orders?

The largest population stability index (PSI) in the unchanged test set was 0.0031. After the simulated change, distance reached 4.895 and weather reached 0.233. Both changes crossed the alert threshold of 0.20.

The Kolmogorov–Smirnov (KS) test compares each numeric distribution after dropping missing values. PSI uses training deciles, merges duplicate boundaries and puts new extremes in the outer bins. An empty bin receives a share of 0.0001. PSI sums (actual share − reference share) × ln(actual share / reference share). The binary promotion flag collapses into one bin, giving zero PSI even if offer usage changes. The KS column provides a second check. Missing weather is a fourth category with 193 training and 46 test rows. The other categories are clear, rain and heavy rain.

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

At the same cutoff of 0.57, the model flagged 17.84% of orders in Hyderabad and 22.29% in Mumbai. The difference in selection rates (demographic parity gap) was 0.0445. The difference between the highest and lowest recall (equal opportunity gap) was 0.1043. The ratio of the lowest to highest selection rate was **0.8005**, just above the 0.80 review threshold. With only 25 to 41 cancellations per city, one extra correct flag can move recall by as much as 4.0 percentage points. Review false alarms and missed cancellations in each city over a longer period before changing the cutoff. That takes more staff time but reduces the risk of acting on a noisy result.

## Who gets a message or a call?

On the test set, 362 of the 461 flagged customers completed their orders. Calling every one of them would create a lot of unnecessary work. The following policy reserves calls for the orders with the highest scores.

| Risk score         | Action                         |   Orders |   Per 1,000 |   Missed |   False alerts |   INR per 1,000 |
|:-------------------|:-------------------------------|---------:|------------:|---------:|---------------:|----------------:|
| Below 0.57         | No action                      |     1931 |   807.2742  |       58 |              0 |       2909.699  |
| 0.57 to below 0.72 | Proactive confirmation message |      256 |   107.0234  |        0 |            222 |       1392.14   |
| 0.72 and above     | Human support call             |      205 |    85.70234 |        0 |            140 |        877.9264 |

The first cutoff minimises cost on out-of-fold training predictions. The second is the first higher cutoff at which at least 30% of flags were correct. This proposed rule aims to keep the call list manageable. The volumes reflect the test orders. The cost calculation uses ₹120 per missed cancellation and ₹15 for each false alert. It treats messages and calls alike because separate prices were unavailable. An agent checks the order before taking action. No score automatically cancels an order.

## Privacy review

The table considers how each field could be used if these orders were real. An order number can lead directly to a transaction. A policy code points only to a document.

| File              | Column or key       | Classification    | Reason                                                      |
|:------------------|:--------------------|:------------------|:------------------------------------------------------------|
| orders.csv        | order_id            | Direct identifier | Links the order to a transaction and any refund.            |
| orders.csv        | customer_id         | Direct identifier | Links repeated orders to one account.                       |
| orders.csv        | restaurant_id       | Direct identifier | Looks up a specific restaurant.                             |
| orders.csv        | order_ts            | Quasi-identifier  | An exact time can match a payment receipt.                  |
| orders.csv        | city                | Quasi-identifier  | Narrows the set of possible customers.                      |
| orders.csv        | items               | Quasi-identifier  | Can help match a particular basket to a receipt.            |
| orders.csv        | order_value_inr     | Quasi-identifier  | A time and amount can match a payment.                      |
| orders.csv        | distance_km         | Quasi-identifier  | Distance from a known restaurant narrows the delivery area. |
| orders.csv        | prep_time_min       | Quasi-identifier  | Can match a kitchen dispatch record.                        |
| orders.csv        | rider_load          | Quasi-identifier  | Can match a dispatch shift when combined with time.         |
| orders.csv        | weather             | Quasi-identifier  | A local weather event can narrow the ordering period.       |
| orders.csv        | payment_mode        | Quasi-identifier  | Narrows a search in transaction records.                    |
| orders.csv        | promo_used          | Non-identifying   | Indicates whether a discount applied.                       |
| orders.csv        | delivery_time_min   | Quasi-identifier  | Can help match pickup and arrival records.                  |
| orders.csv        | cancelled           | Non-identifying   | A binary outcome shared across orders.                      |
| orders.csv        | refund_issued       | Non-identifying   | A binary outcome with no payment reference.                 |
| customers.csv     | customer_id         | Direct identifier | Links repeated orders to one account.                       |
| customers.csv     | city                | Quasi-identifier  | Narrows the set of possible customers.                      |
| customers.csv     | monthly_orders      | Quasi-identifier  | Can distinguish a very frequent buyer.                      |
| customers.csv     | avg_order_value_inr | Quasi-identifier  | Spending patterns can help identify repeat customers.       |
| customers.csv     | promo_share         | Quasi-identifier  | Can be linked with other purchasing habits.                 |
| customers.csv     | late_night_share    | Quasi-identifier  | Describes a customer’s ordering routine.                    |
| restaurants.csv   | restaurant_id       | Direct identifier | Looks up a specific restaurant.                             |
| restaurants.csv   | cuisine             | Quasi-identifier  | Narrows the choice of restaurants in a city.                |
| restaurants.csv   | rating              | Quasi-identifier  | A rating history or venue score can be matched elsewhere.   |
| restaurants.csv   | avg_prep_min        | Quasi-identifier  | May help distinguish restaurants with similar menus.        |
| restaurants.csv   | price_tier          | Quasi-identifier  | Helps distinguish venues when paired with cuisine.          |
| tickets.csv       | ticket_id           | Direct identifier | Retrieves an individual support conversation.               |
| tickets.csv       | text                | Direct identifier | Free text could include names or contact details.           |
| tickets.csv       | category            | Non-identifying   | A routing label shared by many tickets.                     |
| interactions.csv  | user_id             | Direct identifier | Links a person’s ratings within the separate panel.         |
| interactions.csv  | restaurant_id       | Direct identifier | Looks up a specific restaurant.                             |
| interactions.csv  | rating              | Quasi-identifier  | A rating history or venue score can be matched elsewhere.   |
| anomaly_truth.csv | order_id            | Direct identifier | Links the order to a transaction and any refund.            |
| help_center.json  | doc_id              | Non-identifying   | Identifies a policy document.                               |
| help_center.json  | text                | Non-identifying   | A fictional policy statement.                               |
| golden_set.json   | expected_doc_id     | Non-identifying   | Names the reference policy for a test question.             |
| golden_set.json   | question            | Non-identifying   | A scripted question with no account details.                |

Pseudonymisation replaces identity fields with substitutes that can still be linked with additional information. Anonymisation removes the realistic ability to link a record back to an individual. The prediction logs omit customer, order and restaurant IDs because aggregate counts and latency checks do not need them. Restrict access even to these logs because exact timestamps can sometimes be linked to external events.
