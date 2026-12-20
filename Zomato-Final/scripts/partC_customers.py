"""Customer groups, unusual baskets and an independent ratings experiment."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import zscore
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support, root_mean_squared_error
from sklearn.model_selection import train_test_split
from src.recommend import RestaurantRatings
from src.report import report, table

SEED = 42


def segments():
    features = pd.read_csv("data/customers.csv")[
        ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    ]
    X = StandardScaler().fit_transform(features)
    # pdist uses the same upper-triangle ordering as triu_indices.
    distances = pdist(X)
    left, right = np.triu_indices(len(X), k=1)
    choices = {}
    scores = []
    for k in range(2, 8):
        model = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(X)
        same = model.labels_[left] == model.labels_[right]
        dunn = distances[~same].min() / distances[same].max()
        scores.append([k, model.inertia_, dunn])
        choices[k] = model
    k = 3
    selected = choices[k]
    means = features.groupby(selected.labels_).mean()
    means.insert(0, "customers", np.bincount(selected.labels_))
    groups = {}
    for i, r in means.iterrows():
        if r.promo_share > 0.3:
            groups[i] = (
                "Frequent deal users",
                "Test a loyalty coupon after the next three orders.",
            )
        elif r.late_night_share > 0.25:
            groups[i] = (
                "Late evening spenders",
                "Extend kitchen coverage after 10 pm for popular items.",
            )
        else:
            groups[i] = (
                "Occasional small baskets",
                "Offer a low-cost single meal at lunch.",
            )
    means.insert(0, "segment", [groups[i][0] for i in means.index])
    means["action"] = [groups[i][1] for i in means.index]
    pca = PCA(svd_solver="full", random_state=SEED).fit(X)
    ratios = pca.explained_variance_ratio_
    assert abs(ratios.sum() - 1) < 1e-6
    needed = 1 + np.searchsorted(ratios.cumsum(), 0.95)
    coords = pca.transform(selected.cluster_centers_)[:, :2]
    return [
        "## Customer groups",
        "Each behaviour was centred and scaled to unit variance before clustering. Each K used 10 starts. "
        "Dunn divides the closest cross-group pair distance by the largest within-group distance.",
        table(scores, ["K", "Within-cluster sum of squares", "Dunn"], 7),
        f"Moving from two groups to three reduces the sum of squares by {1-scores[1][1]/scores[0][1]:.1%}. "
        f"The next group reduces it by only {1-scores[2][1]/scores[1][1]:.1%}. "
        f"Three is the elbow. The highest Dunn value occurs at K = {max(scores,key=lambda r:r[2])[0]}. "
        "The steep loss in separation when splitting further also favours three groups.",
        "### Profiles in original units",
        table(means),
        "### Principal components",
        table(
            [[i + 1, v, ratios.cumsum()[i]] for i, v in enumerate(ratios)],
            ["Component", "Variance share", "Cumulative share"],
            9,
        ),
        f"{needed} components cover at least 95% of the variance. The following points are projections of the standardised cluster centres.",
        table(
            [[groups[i][0], *xy] for i, xy in enumerate(coords)],
            ["Segment", "PC1", "PC2"],
        ),
        "PCA keeps directions with high variance, so a small group with a distinct ordering habit can be hard to see. "
        "The signs and weights of a component are also harder to interpret than a quantity such as orders per month.",
    ]


def anomalies():
    train = pd.read_csv("data/train.csv")
    orders = pd.concat([train, pd.read_csv("data/test.csv")], ignore_index=True)
    X = orders[
        ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    ]
    X = X.fillna(X.median())
    amounts = X.order_value_inr
    q1, q3 = amounts.quantile([0.25, 0.75])
    pad = 1.5 * (q3 - q1)
    flags = {
        "Z-score": np.abs(zscore(amounts)) > 3,
        "IQR": ~amounts.between(q1 - pad, q3 + pad),
    }
    for rate in [0.005, 0.01, 0.02]:
        flags[rate] = (
            IsolationForest(contamination=rate, random_state=SEED).fit_predict(X) == -1
        )
    truth = orders.order_id.isin(pd.read_csv("data/anomaly_truth.csv").order_id)

    def score(key, label):
        marked = flags[key]
        metrics = precision_recall_fscore_support(
            truth, marked, average="binary", zero_division=0
        )
        return [label, int(marked.sum()), int((truth & marked).sum()), *metrics[:3]]

    header = ["Detector", "Flagged", "True positives", "Precision", "Recall", "F1"]
    comparison = [
        score("Z-score", "Absolute z > 3"),
        score("IQR", "1.5 IQR"),
        score(0.01, "Isolation forest 1%"),
    ]
    sensitivity = [score(r, f"{r:.1%}") for r in [0.005, 0.01, 0.02]]
    return [
        "## Unusual baskets",
        f"This separate analysis combines all {len(orders):,} cleaned rows, including {truth.sum()} labelled anomalies. "
        "Median filling and the IQR fences here use the combined data. The modelling files remain unchanged. "
        "The reference IDs enter only after scoring.",
        table(comparison, header),
        table(sensitivity, ["Contamination"] + header[1:]),
        f"The simple z-score rule is a good first review filter here. It caught {comparison[0][2]} of {truth.sum()} anomalies "
        f"and generated {comparison[0][1]-comparison[0][2]} false alarms. Training basket skewness is {train.order_value_inr.skew():.2f}. "
        "Despite that skew, the injected baskets are far enough from ordinary spending to stand out. "
        "More extreme purchases could inflate the mean and standard deviation and mask unusual orders. "
        "Monitor the flagged amounts and compare against a robust rule before using it on new data.",
    ]


def recommendations():
    ratings = pd.read_csv("data/interactions.csv")
    train, test = train_test_split(ratings, test_size=0.2, random_state=SEED)
    model = RestaurantRatings().fit(train)
    pred = [model.predict(r.user_id, r.restaurant_id) for r in test.itertuples()]
    baseline = root_mean_squared_error(test.rating, np.full(len(test), model.overall))
    rmse = root_mean_squared_error(test.rating, pred)
    assert rmse < baseline
    # Only refit after both errors have been measured.
    model.fit(ratings)
    rows = []
    for user in (1, 2, 3):
        top = model.top_five(user)
        assert len(top) == 5 and not (
            set(dict(top)) & set(ratings.loc[ratings.user_id.eq(user), "restaurant_id"])
        )
        rows.extend([[user, i, item, score] for i, (item, score) in enumerate(top, 1)])
    text = f"Rating RMSE fell from {baseline:.4f} to {rmse:.4f}."
    return [
        "## Restaurant recommendations",
        f"The panel contains {len(ratings):,} ratings. Of the 3,000 × 80 possible entries, {1-len(ratings)/(3000*80):.4%} are missing. "
        f"Using only the {ratings.user_id.nunique():,} active users gives {1-len(ratings)/(ratings.user_id.nunique()*80):.4%} sparsity. "
        "These users are separate from the customer table.",
        "The training portion supplies user means and item cosine similarities. Missing centred values count as zero. "
        "Each estimate adds a weighted average of up to ten positively similar rated items to the user mean. "
        "Weights are divided by their absolute sum. Ties favour lower restaurant IDs. Without neighbours the prediction falls back to the user mean, or to the training mean for a new user.",
        table(
            [["Global training mean", baseline], ["Item neighbours", rmse]],
            ["Predictor", "Test RMSE"],
            7,
        ),
        f"{text} With so many empty cells, a small set of restaurants can still reveal a user’s preferences. "
        "The global average loses that information. Some users have little overlap, so repeated scores are expected.",
        "### Unrated restaurants after refitting on all ratings",
        "Scores are rounded to six decimal places before sorting by descending score and ascending ID.",
        table(rows, ["User", "Rank", "Restaurant", "Predicted rating"], 8),
    ], text


if __name__ == "__main__":
    groups = segments()
    unusual = anomalies()
    recs, summary = recommendations()
    report(
        "partC_customer_intelligence",
        "# Customer behaviour and recommendations",
        *groups,
        *unusual,
        *recs,
    )
    print(summary)
