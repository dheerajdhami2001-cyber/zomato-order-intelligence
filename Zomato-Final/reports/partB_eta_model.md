# Predicting delivery time at checkout

Estimate delivery_time_min by regression. A constant prediction of the training mean is the baseline. Success requires a reduction of at least 30% in test root mean squared error.

Lasso achieves 5.579 minutes RMSE versus 14.750 for the training mean. Reduction 62.17%. Target met. Mean absolute error is 4.145 minutes per order. Test R² is 0.8569.

## Availability and validation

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

Training frequencies use no labels and are fixed for all folds. Unknown restaurants receive zero. Each fold fits its own medians, modes, numeric scaling and categories. The wet-distance interaction, basket bands and hour terms use fixed definitions. The first category is dropped to avoid collinearity with the intercept.

Rank including intercept 31/31. Each candidate uses the same five shuffled folds. A separate fixed 80/20 split within training supplies all validation scores and sets the boosting round count. The fixed-round CV result for this candidate can be optimistic because its stopping split overlaps the folds. The lowest mean CV RMSE selects the configuration before the test set is opened.

Chosen parameters {"alpha": 0.01}. CV RMSE 5.4154, validation RMSE 5.4127.

## Largest adjusted linear associations

| Term               |   Change in minutes | Contrast               |
|:-------------------|--------------------:|:-----------------------|
| weather_heavy_rain |             14.038  | versus clear           |
| distance_km        |             11.333  | per standard deviation |
| weather_rain       |              5.9784 | versus clear           |

Other design columns are held fixed. These coefficients describe associations, including the separately modelled wet-distance term.

## Neighbours · best k = 15

|   k |   CV RMSE |
|----:|----------:|
|   3 |    8.623  |
|   5 |    8.2068 |
|   7 |    8.0253 |
|   9 |    7.9613 |
|  11 |    7.9106 |
|  13 |    7.9236 |
|  15 |    7.9073 |
|  17 |    7.9103 |
|  19 |    7.9199 |
|  21 |    7.9405 |
|  23 |    7.9626 |
|  25 |    7.9908 |
|  27 |    8.0114 |
|  29 |    8.0314 |
|  31 |    8.0623 |

## Exhaustive search

| family     |       alpha |   CV RMSE |
|:-----------|------------:|----------:|
| Ridge      |  1e-05      |    5.4194 |
| Ridge      |  5.6234e-05 |    5.4194 |
| Ridge      |  0.00031623 |    5.4194 |
| Ridge      |  0.0017783  |    5.4194 |
| Ridge      |  0.01       |    5.4194 |
| Ridge      |  0.056234   |    5.4194 |
| Ridge      |  0.31623    |    5.4194 |
| Ridge      |  1.7783     |    5.4194 |
| Ridge      | 10          |    5.4203 |
| Lasso      |  1e-05      |    5.4194 |
| Lasso      |  5.6234e-05 |    5.4193 |
| Lasso      |  0.00031623 |    5.4191 |
| Lasso      |  0.0017783  |    5.418  |
| Lasso      |  0.01       |    5.4154 |
| Lasso      |  0.056234   |    5.4282 |
| Lasso      |  0.31623    |    5.7786 |
| Lasso      |  1.7783     |    7.1891 |
| Lasso      | 10          |   13.503  |
| ElasticNet |  1e-05      |    5.4194 |
| ElasticNet |  5.6234e-05 |    5.4193 |
| ElasticNet |  0.00031623 |    5.4192 |
| ElasticNet |  0.0017783  |    5.4192 |
| ElasticNet |  0.01       |    5.4325 |
| ElasticNet |  0.056234   |    5.6034 |
| ElasticNet |  0.31623    |    6.2279 |
| ElasticNet |  1.7783     |    9.0186 |
| ElasticNet | 10          |   13.648  |

### Lowest errors

| family     |     alpha |   CV RMSE |
|:-----------|----------:|----------:|
| ElasticNet | 0.0017783 |    5.4192 |
| Lasso      | 0.01      |    5.4154 |
| Ridge      | 0.31623   |    5.4194 |

Lasso gives 12 zeros (items, rating, hour, sin_hour, restaurant_count, city_Delhi, city_Mumbai, city_Pune, payment_mode_cod, payment_mode_wallet, cuisine_Pizza, basket_band_small). The L1 penalty has a corner at zero, allowing exact exclusion. Ridge shrinks smoothly and rarely reaches zero. A zero dummy gives the reference category the same fitted effect.

## Trees

Forest OOB R² 0.8345 versus validation R² 0.8347. XGBoost best iteration 96 (zero based). The random search covers 20 further configurations.

| Feature      |   Impurity share |
|:-------------|-----------------:|
| distance_km  |         0.68762  |
| avg_prep_min |         0.12998  |
| wet_km       |         0.068278 |
| rider_load   |         0.028301 |
| peak         |         0.024268 |

| Feature      |   Permutation RMSE increase |
|:-------------|----------------------------:|
| distance_km  |                     9.809   |
| avg_prep_min |                     2.8601  |
| wet_km       |                     1.7974  |
| peak         |                     0.72415 |
| rider_load   |                     0.68698 |

Impurity rewards frequent useful splits. Permuting one of two correlated predictors can have little impact if the other still carries the signal.

## Held-out errors

Mean actual minus predicted 0.0067 minutes, sample SD 5.5803. Distance cutoffs are ≤3 km, over 3 through 7 km, and over 7 km.

| Segment   |   Orders |   RMSE (min) |   Residual SD (min) |
|:----------|---------:|-------------:|--------------------:|
| Bengaluru |      518 |       5.2816 |              5.2867 |
| Delhi     |      450 |       5.4817 |              5.4855 |
| Hyderabad |      426 |       5.4273 |              5.4333 |
| Mumbai    |      525 |       5.4275 |              5.4292 |
| Pune      |      473 |       6.2491 |              6.2492 |

| Segment          |   Orders |   RMSE (min) |   Residual SD (min) |
|:-----------------|---------:|-------------:|--------------------:|
| distance missing |       91 |      14.178  |             14.163  |
| long             |      330 |       6.305  |              6.3123 |
| medium           |     1021 |       4.9578 |              4.9568 |
| short            |      950 |       4.3467 |              4.349  |

Spread increases across the known distances. The largest band RMSE occurs for distance missing orders. Show a wider time range when location data are incomplete. Historical kitchen averages miss current delays, and synthetic traffic patterns may differ from live orders.

Saved models/eta_pipeline.joblib (3372 bytes). SHA-256 `eb694da4c34a7cf15b10d875182dc5a2b8f4af4eec67913617d5279053290729`. Never load untrusted model files.
