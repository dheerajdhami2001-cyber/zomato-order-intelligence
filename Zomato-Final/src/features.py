from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer

INPUTS = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]
NUM = [
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "peak",
    "sin_hour",
    "cos_hour",
    "restaurant_count",
    "wet_km",
]
CAT = ["weather", "city", "payment_mode", "cuisine", "basket_band"]
REGISTER = """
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
"""


@lru_cache(maxsize=1)
def restaurants():
    return pd.read_csv("data/restaurants.csv").set_index("restaurant_id")


def build_features(df, freq_counts):
    out = df.join(restaurants(), on="restaurant_id", validate="m:1")
    h = pd.to_datetime(out.order_ts).dt.hour
    out["hour"] = h
    out["peak"] = h.between(19, 21).astype(int)
    out["sin_hour"] = np.sin(h * np.pi / 12)
    out["cos_hour"] = np.cos(h * np.pi / 12)
    out["restaurant_count"] = out.restaurant_id.map(freq_counts).fillna(0)
    out["wet_km"] = out.distance_km * out.weather.isin(["rain", "heavy_rain"])
    out["basket_band"] = pd.cut(
        out["items"], [0, 2, 5, np.inf], labels=["small", "medium", "large"]
    ).astype(object)
    return out


def prepare(train, tree=False, leak=False):
    freq_counts = train.restaurant_id.value_counts().to_dict()
    numbers = NUM + (["refund_issued", "delivery_time_min"] if leak else [])
    columns = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                numbers,
            ),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(
                        drop=None if tree else "first",
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
                CAT,
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            (
                "build_features",
                FunctionTransformer(
                    build_features, kw_args={"freq_counts": freq_counts}
                ),
            ),
            ("columns", columns),
        ]
    )
