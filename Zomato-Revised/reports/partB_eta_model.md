# How close is the delivery estimate?

On 2,392 test orders, the Lasso estimate was off by **4.15 minutes on average** in either direction. The largest errors came from the 91 orders with no recorded distance. Their RMSE was 14.18 minutes, compared with 4.94 when distance was available.

## What counts as an improvement?

The regression target is `delivery_time_min`. A simple starting point is to show every customer the average delivery time from the training set. Root mean squared error (RMSE) gives extra weight to large misses and keeps the result in minutes.

The baseline RMSE was 14.750 minutes. A 30% improvement required a score of 10.325 or less. The final test RMSE was **5.579**, a 62.17% reduction. Test R² was 0.8569.

## Information available at checkout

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

Each restaurant’s order count comes from the training split. The lookup uses no outcome labels, stays fixed across folds and returns zero for a new restaurant. Each fold learns its own medians, modes, scaling and category levels. Dropping one category per field keeps the linear coefficients identifiable.

The design matrix, including the intercept, has rank 31 across 31 columns.

## Model selection

All 65 trials used the same five shuffled folds. The table shows the best run in each family, ranked by mean cross-validation RMSE. The validation column comes from the same 80/20 split of the training data throughout. Only the selected model was refitted on the entire training set for final testing.

| Model                 |   Mean CV RMSE |   Fold SD |   Validation RMSE |
|:----------------------|---------------:|----------:|------------------:|
| Lasso                 |        5.41544 |  0.168582 |           5.41267 |
| ElasticNet            |        5.41917 |  0.169222 |           5.41605 |
| Ridge                 |        5.41937 |  0.169287 |           5.42032 |
| LinearRegression      |        5.41938 |  0.169287 |           5.42052 |
| XGBRegressor          |        5.54049 |  0.17065  |           5.52898 |
| RandomForestRegressor |        5.90301 |  0.182382 |           5.81641 |
| KNeighborsRegressor   |        7.90731 |  0.217794 |           7.84365 |

The winning settings were `{"alpha": 0.01}`. The full search and the single FINAL row are in [the experiment log](../experiments/experiment_log.csv).

## What the linear model learned

| Term               |   Change in minutes | Comparison             |
|:-------------------|--------------------:|:-----------------------|
| weather_heavy_rain |             14.038  | versus clear           |
| distance_km        |             11.333  | per standard deviation |
| weather_rain       |              5.9784 | versus clear           |

Clear weather is the reference. The two weather coefficients describe the difference at a fixed value of the rain–distance interaction. The distance coefficient is the change for one training standard deviation of distance. The model also has a separate distance term for wet weather, so the effect of rain depends on the length of the trip.

### Nearest neighbours

The best result came from 15 neighbours. All numeric inputs were scaled before measuring distance.

|   Neighbours |   CV RMSE |
|-------------:|----------:|
|            3 |    8.623  |
|            5 |    8.2068 |
|            7 |    8.0253 |
|            9 |    7.9613 |
|           11 |    7.9106 |
|           13 |    7.9236 |
|           15 |    7.9073 |
|           17 |    7.9103 |
|           19 |    7.9199 |
|           21 |    7.9405 |
|           23 |    7.9626 |
|           25 |    7.9908 |
|           27 |    8.0114 |
|           29 |    8.0314 |
|           31 |    8.0623 |

### Regularisation

| family     |     alpha |   CV RMSE |
|:-----------|----------:|----------:|
| ElasticNet | 0.0017783 |    5.4192 |
| Lasso      | 0.01      |    5.4154 |
| Ridge      | 0.31623   |    5.4194 |

Lasso set 12 coefficients to zero. Its absolute-value penalty has a corner at zero, which lets the optimiser drop a term entirely. Ridge applies a smooth squared penalty and usually leaves a small coefficient. For a dummy variable, zero means the fitted difference from the reference category is zero.

Terms removed by Lasso include `items`, `rating`, `hour`, `sin_hour`, `restaurant_count`, `city_Delhi`, `city_Mumbai`, `city_Pune`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_Pizza`, `basket_band_small`.

<details><summary>All penalty strengths and cross-validation scores</summary>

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

</details>

### Tree models

The random forest scored 0.8345 R² on out-of-bag predictions and 0.8347 on validation. XGBoost reached its best validation result at iteration 96 (counting from zero). Early stopping ran only on the validation split. That split overlaps the training folds, so the cross-validation estimate for the resulting fixed round count may be optimistic. The random search compared 20 more XGBoost settings.

| Feature      |   Share of impurity reduction |
|:-------------|------------------------------:|
| distance_km  |                      0.68762  |
| avg_prep_min |                      0.12998  |
| wet_km       |                      0.068278 |
| rider_load   |                      0.028301 |
| peak         |                      0.024268 |

| Feature      |   RMSE increase after shuffling (min) |
|:-------------|--------------------------------------:|
| distance_km  |                               9.809   |
| avg_prep_min |                               2.8601  |
| wet_km       |                               1.7974  |
| peak         |                               0.72415 |
| rider_load   |                               0.68698 |

Both rankings put distance first. The first measure credits features used in splits. The second measures the damage when a feature is shuffled. A correlated feature can still carry some of the same information.

## Where the estimate misses

Subtracting the estimate from the actual time gives a mean residual of 0.0067 minutes and a sample standard deviation of 5.5803. Early and late deliveries can cancel each other out in the mean.

| Segment   |   Orders |   RMSE (min) |   Residual SD (min) |
|:----------|---------:|-------------:|--------------------:|
| Bengaluru |      518 |       5.2816 |              5.2867 |
| Delhi     |      450 |       5.4817 |              5.4855 |
| Hyderabad |      426 |       5.4273 |              5.4333 |
| Mumbai    |      525 |       5.4275 |              5.4292 |
| Pune      |      473 |       6.2491 |              6.2492 |

Short trips cover up to 3 km, medium trips more than 3 km through 7 km, and long trips over 7 km. Orders without distance have their own row.

| Segment          |   Orders |   RMSE (min) |   Residual SD (min) |
|:-----------------|---------:|-------------:|--------------------:|
| short            |      950 |       4.3467 |              4.349  |
| medium           |     1021 |       4.9578 |              4.9568 |
| long             |      330 |       6.305  |              6.3123 |
| distance missing |       91 |      14.178  |             14.163  |

Residual spread rises from 4.35 minutes on short trips to 6.31 on long ones. When a distance is missing, the pipeline substitutes the training median. A nearby delivery and a long trip can then look alike. The app should ask for a location check before promising a narrow delivery window. The restaurant average also misses sudden kitchen delays.

## Saved pipeline

`models/eta_pipeline.joblib` · 3,372 bytes. Load only files from a trusted source.

SHA-256 `eb694da4c34a7cf15b10d875182dc5a2b8f4af4eec67913617d5279053290729`
