# Customer behaviour and recommendations

## Customer groups

Each behaviour was centred and scaled to unit variance before clustering. Each K used 10 starts. Dunn divides the closest cross-group pair distance by the largest within-group distance.

|   K |   Within-cluster sum of squares |       Dunn |
|----:|--------------------------------:|-----------:|
|   2 |                       3587.043  | 0.1740477  |
|   3 |                        900.6426 | 0.3341825  |
|   4 |                        811.7905 | 0.01084212 |
|   5 |                        741.7513 | 0.01376965 |
|   6 |                        702.1487 | 0.0281654  |
|   7 |                        667.2131 | 0.0281654  |

Moving from two groups to three reduces the sum of squares by 74.9%. The next group reduces it by only 9.9%. Three is the elbow. The highest Dunn value occurs at K = 3. The steep loss in separation when splitting further also favours three groups.

### Profiles in original units

| segment                  |   customers |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | action                                                 |
|:-------------------------|------------:|-----------------:|----------------------:|--------------:|-------------------:|:-------------------------------------------------------|
| Late evening spenders    |         338 |           5.076  |                647.27 |       0.15012 |           0.4016   | Extend kitchen coverage after 10 pm for popular items. |
| Occasional small baskets |         842 |           3.063  |                280.62 |       0.10084 |           0.054454 | Offer a low-cost single meal at lunch.                 |
| Frequent deal users      |         620 |           9.0079 |                421.31 |       0.45079 |           0.097419 | Test a loyalty coupon after the next three orders.     |

### Principal components

|   Component |   Variance share |   Cumulative share |
|------------:|-----------------:|-------------------:|
|           1 |     0.534105293  |        0.534105293 |
|           2 |     0.404573496  |        0.938678789 |
|           3 |     0.0336991432 |        0.972377932 |
|           4 |     0.0276220676 |        1           |

3 components cover at least 95% of the variance. The following points are projections of the standardised cluster centres.

| Segment                  |     PC1 |       PC2 |
|:-------------------------|--------:|----------:|
| Late evening spenders    |  1.434  |  2.2305   |
| Occasional small baskets | -1.5106 |  0.039807 |
| Frequent deal users      |  1.2697 | -1.27     |

PCA keeps directions with high variance, so a small group with a distinct ordering habit can be hard to see. The signs and weights of a component are also harder to interpret than a quantity such as orders per month.

## Unusual baskets

This separate analysis combines all 11,960 cleaned rows, including 120 labelled anomalies. Median filling and the IQR fences here use the combined data. The modelling files remain unchanged. The reference IDs enter only after scoring.

| Detector            |   Flagged |   True positives |   Precision |   Recall |      F1 |
|:--------------------|----------:|-----------------:|------------:|---------:|--------:|
| Absolute z > 3      |       120 |              120 |     1       |    1     | 1       |
| 1.5 IQR             |       156 |              120 |     0.76923 |    1     | 0.86957 |
| Isolation forest 1% |       120 |              117 |     0.975   |    0.975 | 0.975   |

| Contamination   |   Flagged |   True positives |   Precision |   Recall |      F1 |
|:----------------|----------:|-----------------:|------------:|---------:|--------:|
| 0.5%            |        60 |               60 |       1     |    0.5   | 0.66667 |
| 1.0%            |       120 |              117 |       0.975 |    0.975 | 0.975   |
| 2.0%            |       240 |              120 |       0.5   |    1     | 0.66667 |

The simple z-score rule is a good first review filter here. It caught 120 of 120 anomalies and generated 0 false alarms. Training basket skewness is 10.58. Despite that skew, the injected baskets are far enough from ordinary spending to stand out. More extreme purchases could inflate the mean and standard deviation and mask unusual orders. Monitor the flagged amounts and compare against a robust rule before using it on new data.

## Restaurant recommendations

The panel contains 19,694 ratings. Of the 3,000 × 80 possible entries, 91.7942% are missing. Using only the 2,996 active users gives 91.7832% sparsity. These users are separate from the customer table.

The training portion supplies user means and item cosine similarities. Missing centred values count as zero. Each estimate adds a weighted average of up to ten positively similar rated items to the user mean. Weights are divided by their absolute sum. Ties favour lower restaurant IDs. Without neighbours the prediction falls back to the user mean, or to the training mean for a new user.

| Predictor            |   Test RMSE |
|:---------------------|------------:|
| Global training mean |    1.175105 |
| Item neighbours      |    1.00545  |

Rating RMSE fell from 1.1751 to 1.0055. With so many empty cells, a small set of restaurants can still reveal a user’s preferences. The global average loses that information. Some users have little overlap, so repeated scores are expected.

### Unrated restaurants after refitting on all ratings

Scores are rounded to six decimal places before sorting by descending score and ascending ID.

|   User |   Rank |   Restaurant |   Predicted rating |
|-------:|-------:|-------------:|-------------------:|
|      1 |      1 |           71 |           2.469076 |
|      1 |      2 |           58 |           2.343936 |
|      1 |      3 |           56 |           2.288605 |
|      1 |      4 |           46 |           2.282392 |
|      1 |      5 |            6 |           2.278685 |
|      2 |      1 |           42 |           4.781524 |
|      2 |      2 |           68 |           4.723649 |
|      2 |      3 |           10 |           4.698831 |
|      2 |      4 |            8 |           4.680101 |
|      2 |      5 |           59 |           4.644614 |
|      3 |      1 |            1 |           4        |
|      3 |      2 |           11 |           4        |
|      3 |      3 |           12 |           4        |
|      3 |      4 |           13 |           4        |
|      3 |      5 |           14 |           4        |
