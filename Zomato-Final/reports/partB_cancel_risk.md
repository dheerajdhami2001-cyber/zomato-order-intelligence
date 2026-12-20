# Cancellation risk at checkout

XGBoost chosen at 0.57. Test average precision 0.3426, INR 5179.77 per 1,000 orders.

A positive means an order was cancelled. Never flagging achieves high accuracy while finding no cancellations. ROC-AUC can hide the burden of false alarms among many negatives, so PR-AUC here means average precision, with prevalence as the no-skill level.

| Split   |   Total |   Completed |   Cancelled |   No-skill AP |   Dummy accuracy |
|:--------|--------:|------------:|------------:|--------------:|-----------------:|
| Train   |    9568 |        8942 |         626 |      0.065426 |          0.93457 |
| Test    |    2392 |        2235 |         157 |      0.065635 |          0.93436 |

## Leakage demonstration

|Column|Decision at checkout|
|---|---|
|order_id|Exclude unique key with no repeatable signal.|
|customer_id|Exclude individual identifier to reduce memorisation.|
|restaurant_id|Use for lookup and training frequency only. The numeric key has no magnitude.|
|order_ts|Replace the timestamp with hour, cyclic terms and the evening peak indicator.|
|prep_time_min|Exclude actual kitchen duration because cooking is unfinished. Use historical restaurant average.|
|rider_load|Keep under the assumption that dispatch has a live count of assigned orders when quoting.|
|refund_issued|Exclude downstream event that reveals the outcome.|
|delivery_time_min|ETA target. Exclude from both feature sets because delivery has not occurred.|
|cancelled|Risk target. Exclude from both feature sets because the outcome lies in the future.|
|is_value_outlier|Exclude this derived audit flag so each validation fold remains independent of its fence.|

Including refund and realised delivery time in a diagnostic logistic fit gives test ROC-AUC 0.997789. A refund often follows a cancellation, so this model has access to the answer and is discarded.

## Default threshold and class balancing

| model    |   threshold |   TN |   FP |   FN |   TP |   precision |   recall |      F1 |   PR_AUC |   ROC_AUC |   INR_1000 |
|:---------|------------:|-----:|-----:|-----:|-----:|------------:|---------:|--------:|---------:|----------:|-----------:|
| Logistic |         0.5 | 2226 |    9 |  144 |   13 |     0.59091 | 0.082803 | 0.14525 |  0.33406 |   0.80177 |     7280.5 |
| Balanced |         0.5 | 1636 |  599 |   48 |  109 |     0.15395 | 0.69427  | 0.25202 |  0.33176 |   0.80289 |     6164.3 |

Confusion cells are true negatives, false positives, false negatives and true positives. Precision, recall and F1 computed from the cells match the library for both fits. Labels apply a cutoff to the probability.

|   order |   probability |   label |
|--------:|--------------:|--------:|
|  100376 |  0.023075038  |       0 |
|  105045 |  0.18719909   |       0 |
|  105272 |  0.0095592023 |       0 |
|  104708 |  0.0078363549 |       0 |
|  101619 |  0.56685341   |       1 |

## Stratified five-fold comparison

| model    |   precision |   recall |       F1 |   PR_AUC |   ROC_AUC |    PR_SD |
|:---------|------------:|---------:|---------:|---------:|----------:|---------:|
| XGBoost  |     0.16791 | 0.65815  | 0.2673   |  0.26921 |   0.78223 | 0.032566 |
| Logistic |     0.49792 | 0.052711 | 0.094819 |  0.26831 |   0.78474 | 0.034887 |
| Balanced |     0.14971 | 0.68217  | 0.24549  |  0.26611 |   0.78269 | 0.033949 |
| SMOTE    |     0.15377 | 0.6886   | 0.25133  |  0.26332 |   0.78038 | 0.033505 |
| Forest   |     0.29424 | 0.33239  | 0.31165  |  0.26092 |   0.77497 | 0.030972 |

Each candidate used identical shuffled splits. SMOTE ran only during fitting inside the pipeline. Full one-hot encoding is used for trees and reference levels for logistic models. The top two AP means differ by 0.00090, less than one leading fold SD. Treat this as a near tie.

## Decision tree complexity

| Tree         |   Train AP |   Test AP |        Gap |
|:-------------|-----------:|----------:|-----------:|
| Unrestricted |    1       |  0.086229 |  0.91377   |
| Pruned       |    0.20332 |  0.20712  | -0.0037981 |

Pruning changes the gap by -0.9176. Root Gini = 1 − Σp² = 0.1222916096. Both checks pass at 1e-9. Splits on continuous predictors are in standard deviation units. Leaf weights count completed and cancelled orders respectively.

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

## Cost-based intervention

Training out-of-fold scores were swept from 0.05 through 0.95 by 0.01. At INR 120 per missed cancellation and INR 15 per false alert, the minimum was INR 5565.43 per 1,000 at 0.57. All 91 operating points are in experiments/thresholds.csv. The following results apply fixed cutoffs on the held-out orders.

|   threshold |   TN |   FP |   FN |   TP |   precision |   recall |      F1 |   PR_AUC |   ROC_AUC |   INR_1000 |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|--------:|---------:|----------:|-----------:|
|        0.57 | 1873 |  362 |   58 |   99 |     0.21475 |  0.63057 | 0.32039 |  0.34258 |   0.80267 |     5179.8 |
|        0.5  | 1726 |  509 |   46 |  111 |     0.17903 |  0.70701 | 0.28571 |  0.34258 |   0.80267 |     5499.6 |

## Explaining the XGBoost candidate

Contributions are changes in log odds for the weighted tree, which may differ from the served model. The additivity check includes every feature, even where only three are displayed.

| Term             |   Mean absolute SHAP |
|:-----------------|---------------------:|
| rider_load       |              0.43784 |
| distance_km      |              0.41585 |
| payment_mode_cod |              0.39232 |
| order_value_inr  |              0.37974 |
| promo_used       |              0.22103 |

| Risk    |   Order |          Base | First               | Second                     | Third                    |      Margin |   Absolute error |
|:--------|--------:|--------------:|:--------------------|:---------------------------|:-------------------------|------------:|-----------------:|
| Highest |  107570 | 0.00031498869 | distance_km +0.7743 | weather_heavy_rain +0.7287 | payment_mode_cod +0.5067 |  2.8216496  |    0             |
| Median  |  108264 | 0.00031498869 | rider_load -0.7962  | order_value_inr +0.5557    | distance_km -0.4509      | -0.78533202 |    1.7881393e-07 |
| Lowest  |  104266 | 0.00031498869 | rider_load -1.1489  | promo_used -0.8066         | restaurant_count -0.5093 | -3.8601255  |    1.1920929e-06 |

Order 107570 has distance 10.66 km, rider load 3 and cod payment. The strongest signal, distance_km, pushes the estimate up relative to the model average.

Order 108264 has distance 2.82 km, rider load 0 and upi payment. The strongest signal, rider_load, pushes the estimate down relative to the model average.

Order 104266 has distance unknown, rider load 0 and wallet payment. The strongest signal, rider_load, pushes the estimate down relative to the model average.

All three additivity checks pass. Saved 33853 bytes.
