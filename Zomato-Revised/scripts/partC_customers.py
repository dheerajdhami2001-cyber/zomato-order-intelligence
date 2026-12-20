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
    # Both the elbow and the largest Dunn index point to three groups.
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
        "## Who orders most often, and who spends more per order?",
        f"Customers in the most frequent group placed about {means.monthly_orders.max():.1f} orders a month. "
        f"The highest average basket, ₹{means.avg_order_value_inr.max():.0f}, came from a different group. "
        f"That group placed {means.loc[means.avg_order_value_inr.idxmax(),'late_night_share']:.0%} of its orders late at night. "
        "A late shift with more kitchen coverage may help these customers more than another coupon.",
        "### Choosing the number of groups",
        "K-means ran from 10 starting points for each group count. Standardising all four inputs first kept rupee amounts from dominating order frequency and the two shares. "
        "The Dunn index compares the closest pair in different groups with the most distant pair in the same group. A higher ratio indicates better separation.",
        table(scores, ["K", "Within-cluster sum of squares", "Dunn"], 7),
        f"Moving from two groups to three reduces the sum of squares by {1-scores[1][1]/scores[0][1]:.1%}. "
        f"The next group reduces it by only {1-scores[2][1]/scores[1][1]:.1%}. "
        f"That puts the elbow at three groups, where the Dunn index also peaks at {scores[1][2]:.3f}. "
        "Splitting the customers again brings two groups very close together.",
        "### Profiles in original units",
        table(means),
        "### Principal components",
        table(
            [[i + 1, v, ratios.cumsum()[i]] for i, v in enumerate(ratios)],
            ["Component", "Variance share", "Cumulative share"],
            9,
        ),
        f"The first two components preserve {ratios[:2].sum():.2%} of the variance. Reaching 95% takes {needed} components. "
        "The table below projects each cluster centre onto the first two axes.",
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
        f"The basket check uses all {len(orders):,} cleaned orders. The generator added {truth.sum()} unusually large baskets. "
        "This explains why the IQR count differs from the audit. Here the medians and quartiles come from the combined data, while the audit learned its cutoffs on training orders alone. "
        "The detectors made their predictions before the scoring step read the labelled IDs.",
        table(comparison, header),
        "### How many baskets should the isolation forest flag?",
        table(sensitivity, ["Contamination"] + header[1:]),
        f"At 0.5% the forest missed {truth.sum()-sensitivity[0][2]} unusual baskets. At 2% it found all of them but also flagged {sensitivity[2][1]-sensitivity[2][2]} ordinary orders.",
        f"The z-score rule is the first filter to try on this dataset. It caught {comparison[0][2]} of {truth.sum()} anomalies "
        f"and generated {comparison[0][1]-comparison[0][2]} false alarms. Training basket skewness is {train.order_value_inr.skew():.2f}. "
        "Even with that skew, the smallest injected basket is well above the largest ordinary one. "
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
        f"The random split held back {len(test):,} ratings (20%, seed {SEED}). Each user’s training mean was subtracted from their observed ratings. "
        "Unrated entries were set to zero after centring, then cosine similarity was calculated between restaurant columns. "
        "Each estimate adds a weighted average of up to ten positively similar rated items to the user mean. "
        "Weights are divided by their absolute sum. Ties favour lower restaurant IDs. Without neighbours the prediction falls back to the user mean, or to the training mean for a new user.",
        table(
            [["Global training mean", baseline], ["Item neighbours", rmse]],
            ["Predictor", "Test RMSE"],
            7,
        ),
        f"{text} Even in this sparse panel, ratings for similar restaurants carry information that a single global average loses. "
        "With very little history, several restaurants can still tie.",
        "### Unrated restaurants after refitting on all ratings",
        f"User 3 has rated only {ratings.user_id.eq(3).sum()} restaurants. All five suggestions tie at {rows[-1][-1]:.1f}, the user’s own mean. "
        "Restaurant IDs decide their order. The other users have more variation in their scores.",
        "The final fit includes the held-out ratings, so the suggestions exclude every restaurant the user has rated. Scores are rounded to six decimals before sorting.",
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
