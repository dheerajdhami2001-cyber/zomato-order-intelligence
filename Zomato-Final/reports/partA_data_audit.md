# Part A · Order data audit

**11,960 valid orders** remain after removing 400 exact duplicates and 40 impossible orders. The 80/20 split uses seed 42 and preserves the cancellation mix. Only training orders determine the outlier fences, imputation values and statistical results.

## Cleaning log

Missing cells are counted across distance, preparation time, rider load and weather. The count rises by 240 in step 2 because the literal weather code `NA` becomes a missing value.

| Operation                    |   Rows |   Missing cells |
|:-----------------------------|-------:|----------------:|
| Raw                          |  12400 |            1245 |
| 1 · Remove duplicates        |  12000 |            1200 |
| 2 · Standardise strings      |  12000 |            1440 |
| 3 · Parse dates and amounts  |  12000 |            1440 |
| 4 · Remove impossible orders |  11960 |            1437 |
| Flag · train                 |   9568 |            1148 |
| Flag · test                  |   2392 |             289 |
| Impute · train_imputed       |   9568 |               0 |
| Impute · test_imputed        |   2392 |               0 |

## Defects among distinct raw rows

Each dimension counts affected rows once. A row can have several defects.

| Dimension    | Defect checked                               |   Rows | Treatment                         |
|:-------------|:---------------------------------------------|-------:|:----------------------------------|
| Accuracy     | Zero items or negative distance              |     40 | 4 · Remove invalid rows           |
| Completeness | Blank field or NA token                      |   1382 | 2 · Mark, then impute after split |
| Consistency  | Day-first date, city variant or INR text     |   4408 | 2 and 3 · Normalise and parse     |
| Timeliness   | Outside Jan–Apr 2026, including future dates |      0 | 3 · Validate dates                |

## Training and test files

| Split    |   Rows |   Cancelled |   Cancelled (%) |   Flagged baskets |
|:---------|-------:|------------:|----------------:|------------------:|
| Training |   9568 |         626 |          6.5426 |               124 |
| Test     |   2392 |         157 |          6.5635 |                30 |

Training quartiles are INR 404.00 and INR 1,066.00. The 1.5 IQR fences are INR -589.00 and INR 2,059.00. Flagged baskets stay in the data with their original values. The original splits retain missing entries for later fold-specific preprocessing.

### Values used in both imputed files

| Field         | Training statistic   | Fill value   |
|:--------------|:---------------------|:-------------|
| distance_km   | Median               | 3.56         |
| prep_time_min | Median               | 18.2         |
| rider_load    | Median               | 2.0          |
| weather       | Mode                 | clear        |

## Delivery by city and weather

All 9,568 training rows matched both reference tables. The joins preserved the order count. Cancellation rates are fractions.

| city      | weather    |   mean_minutes |   orders |   cancellation_rate |
|:----------|:-----------|---------------:|---------:|--------------------:|
| Bengaluru | clear      |         51.683 |     1332 |            0.059309 |
| Bengaluru | heavy_rain |         65.616 |      140 |            0.16429  |
| Bengaluru | rain       |         57.988 |      420 |            0.052381 |
| Delhi     | clear      |         51.388 |     1304 |            0.052147 |
| Delhi     | heavy_rain |         64.714 |      149 |            0.13423  |
| Delhi     | rain       |         57.213 |      409 |            0.046455 |
| Hyderabad | clear      |         51.418 |     1249 |            0.056845 |
| Hyderabad | heavy_rain |         65.839 |      119 |            0.11765  |
| Hyderabad | rain       |         56.65  |      365 |            0.063014 |
| Mumbai    | clear      |         51.495 |     1502 |            0.073236 |
| Mumbai    | heavy_rain |         64.611 |      186 |            0.13441  |
| Mumbai    | rain       |         58.15  |      431 |            0.074246 |
| Pune      | clear      |         51.621 |     1372 |            0.05102  |
| Pune      | heavy_rain |         67.694 |      162 |            0.16049  |
| Pune      | rain       |         57.215 |      428 |            0.056075 |

### Percentage of orders above 60 minutes

| city      |   over_60_pct |
|:----------|--------------:|
| Bengaluru |        30.285 |
| Delhi     |        30.72  |
| Hyderabad |        29.198 |
| Mumbai    |        30.109 |
| Pune      |        30.02  |

### Independent NumPy calculation of mean minutes

| city      |   clear |   heavy_rain |   rain |
|:----------|--------:|-------------:|-------:|
| Bengaluru |  51.683 |       65.616 | 57.988 |
| Delhi     |  51.388 |       64.714 | 57.213 |
| Hyderabad |  51.418 |       65.839 | 56.65  |
| Mumbai    |  51.495 |       64.611 | 58.15  |
| Pune      |  51.621 |       67.694 | 57.215 |

The maximum differences from pandas were 3.55e-15 percentage points and 1.07e-13 minutes. Both are below 0.000001.

## Distribution and correlation

| Field             |   Original skewness |   Natural log skewness |
|:------------------|--------------------:|-----------------------:|
| delivery_time_min |             0.71726 |              -0.089204 |
| order_value_inr   |            10.578   |               0.66719  |

The log transform compresses the long upper tail of basket values. The stored rupee amounts stay unchanged.

### Three strongest numeric order features by absolute Pearson correlation

| Field         |   Pearson r |
|:--------------|------------:|
| distance_km   |     0.78201 |
| prep_time_min |     0.37028 |
| rider_load    |     0.19145 |

This comparison excludes identifiers and outcomes. A correlation measures association only.

## Statistical decisions at α = 0.05

The clear and rain groups each contribute a random sample of 500 orders. The city and payment tests use the full imputed training set. At least one normality test rejects, so the comparisons use ranks. These tests cannot establish a difference in means.

| Test                 | H0                  | H1                                |      Statistic |       p-value | Decision                                                                     |
|:---------------------|:--------------------|:----------------------------------|---------------:|--------------:|:-----------------------------------------------------------------------------|
| Clear Shapiro–Wilk W | Normal times        | Non-normal times                  |     0.96582349 | 2.1746675e-09 | Reject normality                                                             |
| Rain Shapiro–Wilk W  | Normal times        | Non-normal times                  |     0.98234381 | 9.2317387e-06 | Reject normality                                                             |
| Mann–Whitney U       | Equal distributions | At least two distributions differ | 89128.5        | 3.9959561e-15 | Evidence of a difference in delivery times across clear and rainy conditions |
| Kruskal–Wallis H     | Equal distributions | At least two distributions differ |     2.9935916  | 0.55889841    | No clear evidence of a difference in delivery times across the five cities   |
| Chi-square, df=3     | Independent         | Associated                        |   182.22491    | 2.9172325e-39 | Payment method is associated with cancellations                              |

### Weather and city

Mean delivery time was 51.50 minutes in the clear sample and 58.28 in rain. The observed difference was 6.78 minutes. A Type I error would mean concluding that weather groups differ when they do not. A Type II error would miss a real difference between them.

### Payment and cancellation

Observed counts by payment mode. Column 0 means completed and column 1 means cancelled.

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

Expected counts under independence

| payment_mode   |         0 |        1 |
|:---------------|----------:|---------:|
| card           | 1810.269  | 126.731  |
| cod            | 1701.858  | 119.1415 |
| upi            | 4577.541  | 320.4586 |
| wallet         |  852.3311 |  59.6689 |

The test compares observed counts with expected counts. It cannot isolate a causal effect of changing the payment method on an otherwise identical order.

### Mean delivery time and 95% confidence interval

The mean is 53.917 minutes (sample SD 14.557, n = 9,568). The 95% interval using mean ± 1.96 × s/√n is **[53.625, 54.208] minutes**. Over repeated comparable samples, about 95% of intervals constructed this way would cover the population mean.

These calculations treat orders as independent. Repeated orders from the same customers or restaurants may make that assumption optimistic.
