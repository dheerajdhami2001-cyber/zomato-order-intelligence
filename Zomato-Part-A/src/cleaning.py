import pandas as pd

FIELDS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def audit(step, df):
    return [step, len(df), int(df[FIELDS].isna().sum().sum())]


def clean_orders(df):
    steps = [audit("Raw", df)]
    d = df.drop_duplicates().copy()
    steps.append(audit("1 · Remove duplicates", d))
    raw = d.copy()
    for col in d.select_dtypes(include=["object", "string"]):
        d[col] = d[col].str.strip()
    d["city"] = d.city.str.title().replace("Bangalore", "Bengaluru")
    d["weather"] = d.weather.replace("NA", float("nan"))
    steps.append(audit("2 · Standardise strings", d))

    day_first = d.order_ts.str.contains("/")
    inconsistent = (
        day_first | raw.city.ne(d.city) | raw.order_value_inr.str.contains("INR")
    )
    d["order_value_inr"] = d.order_value_inr.str.replace(
        "INR |,", "", regex=True
    ).astype(float)
    parsed = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
    for mask, fmt in [(day_first, "%d/%m/%Y %H:%M"), (~day_first, "%Y-%m-%d %H:%M")]:
        parsed.loc[mask] = pd.to_datetime(d.loc[mask, "order_ts"], format=fmt)
    d["order_ts"] = parsed
    steps.append(audit("3 · Parse dates and amounts", d))
    bad = d["items"].eq(0) | d.distance_km.lt(0)
    stale = ~parsed.between("2026-01-01", "2026-04-30 23:59")
    defects = [
        [
            "Accuracy",
            "Zero items or negative distance",
            bad.sum(),
            "4 · Remove invalid rows",
        ],
        [
            "Completeness",
            "Blank field or NA token",
            d[FIELDS].isna().any(axis=1).sum(),
            "2 · Mark, then impute after split",
        ],
        [
            "Consistency",
            "Day-first date, city variant or INR text",
            inconsistent.sum(),
            "2 and 3 · Normalise and parse",
        ],
        [
            "Timeliness",
            "Outside Jan–Apr 2026, including future dates",
            stale.sum(),
            "3 · Validate dates",
        ],
    ]
    d = d.loc[~bad].copy()
    steps.append(audit("4 · Remove impossible orders", d))
    assert not d.duplicated().any() and set(d.city) == CITIES
    assert d["items"].ge(1).all() and d.distance_km.dropna().gt(0).all()
    assert d.order_ts.notna().all() and not stale.any()
    assert pd.api.types.is_numeric_dtype(d.order_value_inr)
    d.attrs.update(steps=steps, defects=defects)
    return d


def flag_outliers(train, test):
    q1, q3 = train.order_value_inr.quantile([0.25, 0.75])
    pad = 1.5 * (q3 - q1)
    return tuple(
        d.assign(
            is_value_outlier=(~d.order_value_inr.between(q1 - pad, q3 + pad)).astype(
                int
            )
        )
        for d in (train, test)
    )


def impute_train_test(train, test):
    fill = train[FIELDS[:-1]].median().to_dict()
    fill["weather"] = train.weather.mode().iloc[0]
    pair = tuple(d.fillna(fill) for d in (train, test))
    assert all(not d.isna().any().any() for d in pair)
    return pair
