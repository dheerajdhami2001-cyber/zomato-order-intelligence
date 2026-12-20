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
"""


@lru_cache(maxsize=1)
def restaurants():
    return pd.read_csv("data/restaurants.csv").set_index("restaurant_id")


def build_features(df, freq_counts):
    """Use the same restaurant counts for a single request and a full batch."""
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
