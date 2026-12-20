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
        "## Distribution and correlation",
        table(skew, ["Field", "Original skewness", "Natural log skewness"]),
        "The log transform compresses the long upper tail of basket values. The stored rupee amounts stay unchanged.",
        "### Three strongest numeric order features by absolute Pearson correlation",
        table(corr.rename("Pearson r").rename_axis("Field").reset_index()),
        "This comparison excludes identifiers and outcomes. A correlation measures association only.",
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
        "The clear and rain groups each contribute a random sample of 500 orders. The city and payment tests use the full imputed training set. "
        + (
            "Neither normality test rejects, so the comparisons use means."
            if normal
            else "At least one normality test rejects, so the comparisons use ranks. These tests cannot establish a difference in means."
        ),
        table(tests, ["Test", "H0", "H1", "Statistic", "p-value", "Decision"], 8),
        "### Weather and city",
        f"Mean delivery time was {samples[0].mean():.2f} minutes in the clear sample and {samples[1].mean():.2f} in rain. "
        f"The observed difference was {samples[1].mean()-samples[0].mean():.2f} minutes. "
        "A Type I error would mean concluding that weather groups differ when they do not. "
        "A Type II error would miss a real difference between them.",
        "### Payment and cancellation",
        "Observed counts by payment mode. Column 0 means completed and column 1 means cancelled.",
        table(observed.reset_index()),
        "Expected counts under independence",
        table(expected.reset_index(), digits=7),
        "The test compares observed counts with expected counts. It cannot isolate a causal effect of changing the payment method on an otherwise identical order.",
        "### Mean delivery time and 95% confidence interval",
        f"The mean is {minutes.mean():.3f} minutes (sample SD {minutes.std(ddof=1):.3f}, n = {len(minutes):,}). "
        f"The 95% interval using mean ± 1.96 × s/√n is **[{minutes.mean()-margin:.3f}, {minutes.mean()+margin:.3f}] minutes**. "
        "Over repeated comparable samples, about 95% of intervals constructed this way would cover the population mean.",
        "These calculations treat orders as independent. Repeated orders from the same customers or restaurants may make that assumption optimistic.",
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
        "# Part A · Order data audit",
        f"**{len(clean):,} valid orders** remain after removing {len(raw)-steps[1][1]:,} exact duplicates and {steps[3][1]-len(clean)} impossible orders. "
        f"The 80/20 split uses seed {SEED} and preserves the cancellation mix. "
        "Only training orders determine the outlier fences, imputation values and statistical results.",
        "## Cleaning log",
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
        f"Training quartiles are INR {q1:,.2f} and INR {q3:,.2f}. The 1.5 IQR fences are INR {q1-pad:,.2f} and INR {q3+pad:,.2f}. "
        "Flagged baskets stay in the data with their original values. The original splits retain missing entries for later fold-specific preprocessing.",
        "### Values used in both imputed files",
        table(fills, ["Field", "Training statistic", "Fill value"]),
        "## Delivery by city and weather",
        f"All {len(joined):,} training rows matched both reference tables. The joins preserved the order count. Cancellation rates are fractions.",
        table(grouped),
        "### Percentage of orders above 60 minutes",
        table(late),
        "### Independent NumPy calculation of mean minutes",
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
