"""Rebuild the four order splits and audit the training data from the project root."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders, flag_outliers, impute_train_test, audit, FIELDS
from src.report import report, table

SEED = 42
ALPHA = 0.05


def save_splits(clean):
    # Split before computing any distributional statistic.
    train, test = train_test_split(
        clean, test_size=0.2, stratify=clean.cancelled, random_state=SEED
    )
    train, test = flag_outliers(train, test)
    assert set(train.order_id).isdisjoint(test.order_id)
    assert len(train) + len(test) == len(clean)
    filled_train, filled_test = impute_train_test(train, test)
    steps = clean.attrs["steps"].copy()
    for name, df in [
        ("train", train),
        ("test", test),
        ("train_imputed", filled_train),
        ("test_imputed", filled_test),
    ]:
        df.to_csv(f"data/{name}.csv", index=False)
        operation = "Impute" if "imputed" in name else "Flag"
        steps.append(audit(f"{operation} · {name}", df))
    return train, test, filled_train, steps


def join_references(orders):
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv").drop(columns="city")
    joined = orders.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="m:1",
        indicator="_merge_restaurant",
    )
    joined = joined.merge(
        customers,
        on="customer_id",
        how="left",
        validate="m:1",
        indicator="_merge_customer",
    )
    assert len(joined) == len(orders)
    assert joined[["_merge_restaurant", "_merge_customer"]].eq("both").all().all()
    return joined


def compare_summaries(joined):
    grouped = joined.groupby(["city", "weather"]).agg(
        mean_minutes=("delivery_time_min", "mean"),
        orders=("order_id", "size"),
        cancellation_rate=("cancelled", "mean"),
    )
    late = (
        joined.delivery_time_min.gt(60)
        .groupby(joined.city)
        .mean()
        .mul(100)
        .rename("over_60_pct")
    )

    # Each indicator column selects one city or weather category.
    minutes = joined.delivery_time_min.to_numpy()
    city, weather = joined.city.to_numpy(), joined.weather.to_numpy()
    city_mask = (city[:, None] == np.unique(city)).astype(float)
    weather_mask = (weather[:, None] == np.unique(weather)).astype(float)
    percentages = 100 * (city_mask.T @ (minutes > 60)) / city_mask.sum(axis=0)
    counts = city_mask.T @ weather_mask
    assert counts.shape == (5, 3) and (counts > 0).all()
    means = city_mask.T @ (weather_mask * minutes[:, None]) / counts
    pct_error = np.max(abs(percentages - late.to_numpy()))
    mean_error = np.max(abs(means - grouped.mean_minutes.unstack().to_numpy()))
    assert pct_error < 1e-6 and mean_error < 1e-6
    matrix = pd.DataFrame(
        means, index=np.unique(city), columns=np.unique(weather)
    ).rename_axis("city")
    return (
        grouped.reset_index(),
        late.reset_index(),
        matrix.reset_index(),
        pct_error,
        mean_error,
    )


def explore(train):
    skew = [
        [c, train[c].skew(), np.log(train[c]).skew()]
        for c in ["delivery_time_min", "order_value_inr"]
    ]
    features = [
        "items",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "order_value_inr",
        "promo_used",
        "is_value_outlier",
    ]
    corr = (
        train[features]
        .corrwith(train.delivery_time_min)
        .sort_values(key=abs, ascending=False)
        .head(3)
    )
    return [
        "## Which order details move with delivery time?",
        table(skew, ["Field", "Original skewness", "Natural log skewness"]),
        "A few very large baskets pull the payment distribution to the right. Taking logs makes the rest of the distribution easier to compare. The saved files keep the original rupee amounts.",
        "### Three strongest numeric order features by absolute Pearson correlation",
        table(corr.rename("Pearson r").rename_axis("Field").reset_index()),
        "Distance has the strongest correlation with delivery time. Preparation time ranks second, but the actual cooking duration is only known later. A checkout estimate can use the restaurant’s usual preparation time instead. The ranking excludes identifiers and outcomes.",
    ]


def statistical_tests(train):
    samples = [
        train.loc[train.weather.eq(w), "delivery_time_min"].sample(
            500, random_state=SEED
        )
        for w in ("clear", "rain")
    ]
    normality = [stats.shapiro(x) for x in samples]
    normal = all(s.pvalue >= ALPHA for s in normality)
    cities = [g.delivery_time_min for _, g in train.groupby("city")]
    weather_test = (
        stats.ttest_ind(*samples, equal_var=False)
        if normal
        else stats.mannwhitneyu(*samples, alternative="two-sided")
    )
    city_test = stats.f_oneway(*cities) if normal else stats.kruskal(*cities)
    observed = pd.crosstab(train.payment_mode, train.cancelled)
    chi, p, dof, expected = stats.chi2_contingency(observed)
    expected = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
    tests = []
    for label, result in zip(("Clear", "Rain"), normality):
        tests.append(
            [
                label + " Shapiro–Wilk W",
                "Normal times",
                "Non-normal times",
                *result,
                (
                    "Reject normality"
                    if result.pvalue < ALPHA
                    else "Insufficient evidence against normality"
                ),
            ]
        )
    effect = "means" if normal else "distributions"
    for label, result, topic in [
        (
            "Welch t" if normal else "Mann–Whitney U",
            weather_test,
            "clear and rainy conditions",
        ),
        ("ANOVA F" if normal else "Kruskal–Wallis H", city_test, "the five cities"),
    ]:
        decision = (
            "Evidence of a difference"
            if result.pvalue < ALPHA
            else "No clear evidence of a difference"
        )
        tests.append(
            [
                label,
                "Equal " + effect,
                "At least two " + effect + " differ",
                *result,
                decision + " in delivery times across " + topic,
            ]
        )
    tests.append(
        [
            f"Chi-square, df={dof}",
            "Independent",
            "Associated",
            chi,
            p,
            (
                "Payment method is associated with cancellations"
                if p < ALPHA
                else "No clear payment link"
            ),
        ]
    )
    minutes = train.delivery_time_min
    margin = 1.96 * minutes.std(ddof=1) / np.sqrt(len(minutes))
    return [
        f"## Statistical decisions at α = {ALPHA}",
        "The weather comparison uses 500 randomly selected orders from each group. The city and payment tests use all imputed training orders. "
        + (
            "Neither sample shows a clear departure from normality, so the tests compare means."
            if normal
            else "The Shapiro–Wilk results give reason to doubt normality. The weather and city comparisons therefore use ranks. The sample means below show the size of the observed difference, while the tests assess the distributions."
        ),
        table(tests, ["Test", "H0", "H1", "Statistic", "p-value", "Decision"], 8),
        "### Weather and city",
        f"Mean delivery time was {samples[0].mean():.2f} minutes in the clear sample and {samples[1].mean():.2f} in rain. "
        f"The gap was {samples[1].mean()-samples[0].mean():.2f} minutes. The evidence supports taking weather into account. The city test alone gives little reason to set a different delivery promise for each city.",
        "A Type I error would mean concluding that weather groups differ when they do not. "
        "A Type II error would miss a real difference between them.",
        "### Payment and cancellation",
        "Observed counts by payment mode. Column 0 means completed and column 1 means cancelled.",
        table(observed.reset_index()),
        "Expected counts under independence",
        table(expected.reset_index(), digits=7),
        f"Cash on delivery stands out. There were {observed.loc['cod',1]} cancellations against {expected.loc['cod',1]:.1f} expected if payment and cancellation were independent. "
        "This association does not tell us what would happen if the same customer switched to UPI. Other order details could differ across payment groups.",
        "### Mean delivery time and 95% confidence interval",
        f"The mean is {minutes.mean():.3f} minutes (sample SD {minutes.std(ddof=1):.3f}, n = {len(minutes):,}). "
        f"The 95% interval using mean ± 1.96 × s/√n is **[{minutes.mean()-margin:.3f}, {minutes.mean()+margin:.3f}] minutes**. "
        "Over repeated comparable samples, about 95% of intervals constructed this way would cover the population mean.",
        "This interval describes uncertainty in the mean. Individual deliveries vary much more. The calculation assumes independent orders, which may be optimistic for repeat customers and busy restaurants.",
    ]


def main():
    raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    clean = clean_orders(raw)
    train, test, filled, steps = save_splits(clean)
    joined = join_references(filled)
    grouped, late, matrix, pct_error, mean_error = compare_summaries(joined)
    q1, q3 = train.order_value_inr.quantile([0.25, 0.75])
    pad = 1.5 * (q3 - q1)
    fills = [[c, "Median", str(train[c].median())] for c in FIELDS[:-1]]
    fills.append(["weather", "Mode", train.weather.mode().iloc[0]])
    report(
        "partA_data_audit",
        "# From raw orders to the modelling split",
        f"Of the {len(raw):,} rows in the export, {len(raw)-len(clean):,} did not belong in the analysis. "
        f"The remaining orders show a consistent pattern. Across the five cities, the share of deliveries taking over an hour ranged from {late.over_60_pct.min():.1f}% to {late.over_60_pct.max():.1f}%. "
        "In every city, the average delivery in heavy rain took more than an hour.",
        "## What changed during cleaning?",
        f"**{len(clean):,} valid orders** remain after removing {len(raw)-steps[1][1]:,} exact duplicates and {steps[3][1]-len(clean)} impossible orders. "
        f"The 80/20 split uses seed {SEED} and preserves the cancellation mix. "
        "Only training orders determine the outlier fences, imputation values and statistical results.",
        "Two fields needed special care. The dates use both year-first and day-first formats. Parsing each format separately keeps a date such as `04/03/2026` in March. "
        "The code also converts each INR amount to a number before looking for unusually large baskets.",
        "Missing cells are counted across distance, preparation time, rider load and weather. "
        f"The count rises by {steps[2][2]-steps[1][2]} in step 2 because the literal weather code `NA` becomes a missing value.",
        table(steps, ["Operation", "Rows", "Missing cells"]),
        "## Defects among distinct raw rows",
        "Each dimension counts affected rows once. A row can have several defects.",
        table(
            clean.attrs["defects"], ["Dimension", "Defect checked", "Rows", "Treatment"]
        ),
        "## Training and test files",
        table(
            [
                [
                    name,
                    len(d),
                    d.cancelled.sum(),
                    d.cancelled.mean() * 100,
                    d.is_value_outlier.sum(),
                ]
                for name, d in [("Training", train), ("Test", test)]
            ],
            ["Split", "Rows", "Cancelled", "Cancelled (%)", "Flagged baskets"],
        ),
        f"The middle half of training orders cost between ₹{q1:,.2f} and ₹{q3:,.2f}. Extending this range by 1.5 times the interquartile range at both ends gives cutoffs of ₹{q1-pad:,.2f} and ₹{q3+pad:,.2f}. "
        "A large order can be genuine, so the flag preserves its value for later investigation. The modelling splits also keep their missing values so that each training fold can learn its own replacements.",
        "### Values used in both imputed files",
        table(fills, ["Field", "Training statistic", "Fill value"]),
        "## Delivery by city and weather",
        f"All {len(joined):,} training orders matched one customer and one restaurant. Cancellation rates below are fractions of each group.",
        table(grouped),
        "### Percentage of orders above 60 minutes",
        table(late),
        "### Checking the group averages with NumPy",
        table(matrix),
        f"The maximum differences from pandas were {pct_error:.3g} percentage points and {mean_error:.3g} minutes. Both are below 0.000001.",
        *explore(filled),
        *statistical_tests(filled),
    )
    print(
        f"Cleaned {len(clean)} orders. Max absolute differences {pct_error:.3g} and {mean_error:.3g}."
    )


if __name__ == "__main__":
    main()
