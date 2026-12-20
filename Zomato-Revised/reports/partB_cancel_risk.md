# Which orders warrant a confirmation?

With a cutoff of **0.57**, XGBoost flagged 461 of 2,392 test orders. It caught 99 of the 157 cancellations. The other 362 alerts went to customers whose orders were completed. That is a reason to start with a short confirmation message and reserve calls for higher scores.

## Why accuracy gives the wrong impression

Predicting that every order will go through gives 93.44% accuracy and catches no cancellations. ROC-AUC can also look reassuring when most orders go through. Precision tells the support team how often an alert is right, and recall tells it how many cancellations it finds. The model comparison uses average precision (AP) to summarise the precision–recall curve. Random ranking has the cancellation rate as its baseline.

| Split   |   Total |   Completed |   Cancelled |   No-skill AP |   Dummy accuracy |
|:--------|--------:|------------:|------------:|--------------:|-----------------:|
| Train   |    9568 |        8942 |         626 |      0.065426 |          0.93457 |
| Test    |    2392 |        2235 |         157 |      0.065635 |          0.93436 |

## The refund column gives away the answer

Logistic regression reached ROC-AUC 0.997789 when it could see refunds and actual delivery times. At checkout, neither is available. The following rules apply to every candidate below.

| Field | How the model uses it at checkout |
| --- | --- |
| `order_id` | Omit. A new order gets a new ID, so its number tells us little about what will happen. |
| `customer_id` | Omit. Repeated visits could let the model memorise a customer. |
| `restaurant_id` | Look up restaurant details and count past orders. The ID itself has no numerical meaning. |
| `order_ts` | Keep the hour, its sine and cosine, and a flag for the 7–9 pm peak. Drop the raw timestamp. |
| `prep_time_min` | The kitchen has yet to finish the order. Use the restaurant’s historical average. |
| `rider_load` | Keep the current workload on the assumption that dispatch can supply it at checkout. |
| `refund_issued` | Omit. A refund can reveal a cancellation that has already happened. |
| `delivery_time_min` | Use as the ETA target only. Actual delivery time is unknown at checkout. |
| `cancelled` | Use as the risk target only. Both models run before the outcome is known. |
| `is_value_outlier` | Keep for the audit only. Its cutoff uses the entire training split, including validation rows. |

## What class weights change

At the default cutoff of 0.50, ordinary logistic regression caught 13 cancellations. Weighting the classes inversely by frequency raised that count to 109, but false alerts rose from 9 to 599.

| model    |   threshold |   TN |   FP |   FN |   TP |   precision |   recall |      F1 |   PR_AUC |   ROC_AUC |   INR_1000 |
|:---------|------------:|-----:|-----:|-----:|-----:|------------:|---------:|--------:|---------:|----------:|-----------:|
| Logistic |         0.5 | 2226 |    9 |  144 |   13 |     0.59091 | 0.082803 | 0.14525 |  0.33406 |   0.80177 |     7280.5 |
| Balanced |         0.5 | 1636 |  599 |   48 |  109 |     0.15395 | 0.69427  | 0.25202 |  0.33176 |   0.80289 |     6164.3 |

TN and TP count correct decisions, FP counts false alerts and FN counts missed cancellations. Precision, recall and F1 calculated from these four counts matched the library values for both fits.

### Five examples from ordinary logistic regression

The probability is the continuous model output. The label changes to 1 at the 0.50 cutoff.

|   order |   probability |   label |
|--------:|--------------:|--------:|
|  100376 |  0.023075038  |       0 |
|  105045 |  0.18719909   |       0 |
|  105272 |  0.0095592023 |       0 |
|  104708 |  0.0078363549 |       0 |
|  101619 |  0.56685341   |       1 |

## Selecting the classifier

Each model used the same five shuffled, stratified folds. Only the training portion of each fold received synthetic SMOTE examples. The tree models used all category indicators. Logistic regression used one reference level per field.

| model    |   precision |   recall |       F1 |   PR_AUC |   ROC_AUC |    PR_SD |
|:---------|------------:|---------:|---------:|---------:|----------:|---------:|
| XGBoost  |     0.16791 | 0.65815  | 0.2673   |  0.26921 |   0.78223 | 0.032566 |
| Logistic |     0.49792 | 0.052711 | 0.094819 |  0.26831 |   0.78474 | 0.034887 |
| Balanced |     0.14971 | 0.68217  | 0.24549  |  0.26611 |   0.78269 | 0.033949 |
| SMOTE    |     0.15377 | 0.6886   | 0.25133  |  0.26332 |   0.78038 | 0.033505 |
| Forest   |     0.29424 | 0.33239  | 0.31165  |  0.26092 |   0.77497 | 0.030972 |

XGBoost had the highest mean AP. Its lead over Logistic was 0.00090. The fold standard deviation for XGBoost was 0.03257. The two models are effectively tied at this sample size.

## What changed after pruning?

| Tree         |   Train AP |   Test AP |        Gap |
|:-------------|-----------:|----------:|-----------:|
| Unrestricted |    1       |  0.086229 |  0.91377   |
| Pruned       |    0.20332 |  0.20712  | -0.0037981 |

The unrestricted tree separated its training examples perfectly but reached only 0.086 AP on unseen orders. Limiting depth to four and requiring at least 50 orders per leaf brought the train–test gap from 0.9138 to -0.0038.

Both trees passed the root impurity check. Computing 1 − Σp² from the two class shares gave 0.1222916096, within 1e-9 of the library value.

<details><summary>Pruned tree rules</summary>

Continuous features use standard deviation units. The two leaf counts are completed orders followed by cancellations.

```text
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- weights: [3617.00, 61.00] class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- weights: [1564.00, 82.00] class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- weights: [1423.00, 92.00] class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- weights: [220.00, 44.00] class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- weights: [1181.00, 102.00] class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- weights: [232.00, 64.00] class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- weights: [55.00, 37.00] class: 0
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- weights: [285.00, 22.00] class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- weights: [104.00, 23.00] class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- weights: [75.00, 24.00] class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.16
|   |   |   |--- distance_km <= 2.19
|   |   |   |   |--- weights: [44.00, 6.00] class: 0
|   |   |   |--- distance_km >  2.19
|   |   |   |   |--- weights: [39.00, 11.00] class: 0
|   |   |--- order_value_inr >  -0.16
|   |   |   |--- hour <= -0.76
|   |   |   |   |--- weights: [40.00, 13.00] class: 0
|   |   |   |--- hour >  -0.76
|   |   |   |   |--- weights: [63.00, 45.00] class: 0

```

</details>

## How much does a false alarm cost?

One missed cancellation costs ₹120, the same as eight false alerts at ₹15 each. On training orders scored out of fold, the lowest cost was ₹5,565.43 per 1,000 at 0.57. The [cost sweep](../experiments/thresholds.csv) covers 0.05 to 0.95 in steps of 0.01. Both cutoffs below were fixed before looking at test results.

|   threshold |   TN |   FP |   FN |   TP |   precision |    recall |        F1 |    PR_AUC |   ROC_AUC |   INR_1000 |
|------------:|-----:|-----:|-----:|-----:|------------:|----------:|----------:|----------:|----------:|-----------:|
|        0.57 | 1873 |  362 |   58 |   99 |   0.2147505 | 0.6305732 | 0.3203883 | 0.3425841 | 0.8026675 |   5179.766 |
|        0.5  | 1726 |  509 |   46 |  111 |   0.1790323 | 0.7070064 | 0.2857143 | 0.3425841 | 0.8026675 |   5499.582 |

Compared with 0.50, the 0.57 cutoff avoided **147 false alerts** and missed **12 more cancellations**. At the stated prices, the estimated cost fell by ₹319.82 per 1,000 orders, to ₹5,179.77. That trade-off depends on how much a call and a wasted dispatch actually cost.

## Why XGBoost flagged some orders

A positive SHAP value increases the model’s log odds of cancellation. A negative one reduces them. The first table ranks features by the average size of that change, regardless of direction.

| Feature          |   Mean absolute SHAP |
|:-----------------|---------------------:|
| rider_load       |              0.43784 |
| distance_km      |              0.41585 |
| payment_mode_cod |              0.39232 |
| order_value_inr  |              0.37974 |
| promo_used       |              0.22103 |

The next three orders span the range of test scores. Only the largest three contributions appear in the table. The check adds every contribution to the base value and compares the result with the raw XGBoost margin.

| Risk    |   Order |          Base | First               | Second                     | Third                    |      Margin |   Absolute error |
|:--------|--------:|--------------:|:--------------------|:---------------------------|:-------------------------|------------:|-----------------:|
| Highest |  107570 | 0.00031498869 | distance_km +0.7743 | weather_heavy_rain +0.7287 | payment_mode_cod +0.5067 |  2.8216496  |    0             |
| Median  |  108264 | 0.00031498869 | rider_load -0.7962  | order_value_inr +0.5557    | distance_km -0.4509      | -0.78533202 |    1.7881393e-07 |
| Lowest  |  104266 | 0.00031498869 | rider_load -1.1489  | promo_used -0.8066         | restaurant_count -0.5093 | -3.8601255  |    1.1920929e-06 |

- **Order 107570** — the 10.66 km trip, heavy rain and cash on delivery all raised the score.
- **Order 108264** — a rider with no other orders lowered the score most, while the ₹1,358 basket pushed it the other way.
- **Order 104266** — a rider with no other orders, the use of a promotion and the restaurant’s order frequency all lowered the score.

All three errors were below 0.0001. The saved pipeline occupies 33,853 bytes.
