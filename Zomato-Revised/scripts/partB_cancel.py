"""Use out-of-fold scores to decide which orders warrant a confirmation."""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from src.features import prepare, INPUTS, REGISTER
from src.report import report, table
from src.risk import metrics, sweep

train = pd.read_csv("data/train.csv")
X, y = train[INPUTS], train.cancelled.to_numpy()


def pipeline(model, tree=False, sample=False, leak=False):
    steps = prepare(train, tree, leak).steps
    if sample:
        steps.append(("smote", SMOTE(random_state=42)))
    return Pipeline(steps + [("model", model)])


candidates = {
    "Logistic": pipeline(LogisticRegression()),
    "Balanced": pipeline(LogisticRegression(class_weight="balanced")),
    "SMOTE": pipeline(LogisticRegression(), sample=True),
    "Forest": pipeline(
        RandomForestClassifier(
            n_estimators=120,
            min_samples_leaf=10,
            random_state=42,
            class_weight="balanced",
            n_jobs=2,
        ),
        tree=True,
    ),
    "XGBoost": pipeline(
        XGBClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.06,
            random_state=42,
            n_jobs=2,
            scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
        ),
        tree=True,
    ),
}
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
oof, comparison = {}, []
for name, pipe in candidates.items():
    # Each order gets one score from a model that never trained on that order.
    pred = np.zeros(len(train))
    rows = []
    for a, b in folds:
        estimator = clone(pipe).fit(X.iloc[a], y[a])
        pred[b] = estimator.predict_proba(X.iloc[b])[:, 1]
        rows.append(metrics(y[b], pred[b]))
    oof[name] = pred
    scores = pd.DataFrame(rows)
    comparison.append(
        dict(
            model=name,
            **scores[["precision", "recall", "F1", "PR_AUC", "ROC_AUC"]]
            .mean()
            .to_dict(),
            PR_SD=scores.PR_AUC.std(ddof=0),
        )
    )
comparison.sort(key=lambda r: -r["PR_AUC"])
winner = comparison[0]["model"]
gap = comparison[0]["PR_AUC"] - comparison[1]["PR_AUC"]
costs = sweep(y, oof[winner])
pd.DataFrame(costs).to_csv("experiments/thresholds.csv", index=False)
opt = min(costs, key=lambda r: r["INR_1000"])
t = opt["threshold"]
for model in candidates.values():
    model.fit(X, y)
best = candidates[winner]
path = Path("models/cancel_pipeline.joblib")
joblib.dump(best, path, compress=3)
assert path.stat().st_size < 25_000_000
Path("models/cancel_threshold.json").write_text(
    json.dumps(dict(model=winner, threshold=t), indent=2)
)

test = pd.read_csv("data/test.csv")
U, z = test[INPUTS], test.cancelled.to_numpy()
prob = best.predict_proba(U)[:, 1]
cost_rows = [metrics(z, prob, q) for q in [t, 0.5]]
# Keep this deliberately leaky fit separate from the deployable candidates.
leak = pipeline(LogisticRegression(), leak=True).fit(train, y)
leaked_auc = roc_auc_score(z, leak.predict_proba(test)[:, 1])
lr = candidates["Logistic"]
lr_prob = lr.predict_proba(U)[:, 1]
stats = [
    dict(model=name, **metrics(z, candidates[name].predict_proba(U)[:, 1]))
    for name in ("Logistic", "Balanced")
]
example = pd.DataFrame(
    dict(order=test.order_id.head(), probability=lr_prob[:5], label=lr.predict(U[:5]))
)
pre = prepare(train, tree=True)
A, B = pre.fit_transform(X), pre.transform(U)
names = pre[-1].get_feature_names_out()
trees = []
gini = 1 - np.sum((np.bincount(y) / len(y)) ** 2)
for label, params in [
    ("Unrestricted", {}),
    ("Pruned", dict(max_depth=4, min_samples_leaf=50)),
]:
    tree = DecisionTreeClassifier(criterion="gini", random_state=42, **params).fit(A, y)
    assert abs(tree.tree_.impurity[0] - gini) < 1e-9
    ap, held = [
        average_precision_score(truth, tree.predict_proba(x)[:, 1])
        for truth, x in [(y, A), (z, B)]
    ]
    trees.append([label, ap, held, ap - held])
rules = export_text(tree, feature_names=list(names), max_depth=4, show_weights=True)
xp = candidates["XGBoost"]
model = xp[-1]
values = shap.TreeExplainer(model)(B)
importance = np.abs(values.values).mean(axis=0)
global_shap = [[names[i], importance[i]] for i in np.argsort(-importance)[:5]]
raw = model.predict(B, output_margin=True)
idx = np.argsort(raw)
local = []
explain = []
for tag, i in [("Highest", idx[-1]), ("Median", idx[len(z) // 2]), ("Lowest", idx[0])]:
    v = values.values[i]
    base = values.base_values[i]
    delta = abs(base + v.sum() - raw[i])
    assert delta < 1e-4
    top = np.argsort(-abs(v))[:3]
    terms = [f"{names[j]} {v[j]:+.4f}" for j in top]
    local.append([tag, int(test.order_id.iloc[i]), base, *terms, raw[i], delta])
    order = test.iloc[i]
    reasons = {
        "distance_km": f"the {order.distance_km:g} km trip",
        "weather_heavy_rain": (
            "heavy rain"
            if order.weather == "heavy_rain"
            else "the absence of heavy rain"
        ),
        "payment_mode_cod": (
            "cash on delivery" if order.payment_mode == "cod" else "prepayment"
        ),
        "rider_load": (
            "a rider with no other orders"
            if order.rider_load == 0
            else f"a rider with {order.rider_load:g} assigned orders"
        ),
        "restaurant_count": "the restaurant’s order frequency",
        "promo_used": (
            "the use of a promotion"
            if order.promo_used
            else "the absence of a promotion"
        ),
        "order_value_inr": f"the ₹{order.order_value_inr:,.0f} basket",
    }

    def describe(index):
        return reasons.get(names[index], names[index].replace("_", " "))

    first, second, third = top
    direction = "raised" if v[first] > 0 else "lowered"
    if np.sign(v[first]) == np.sign(v[second]) == np.sign(v[third]):
        description = f"{describe(first)}, {describe(second)} and {describe(third)} all {direction} the score"
    else:
        description = f"{describe(first)} {direction} the score most, while {describe(second)} pushed it the other way"
    explain.append(f"- **Order {int(order.order_id)}** — {description}.")
counts = [
    [s, len(v), int((v == 0).sum()), int(v.sum()), v.mean(), 1 - v.mean()]
    for s, v in [("Train", y), ("Test", z)]
]
summary = f"{winner} chosen at {t:.2f}. Test average precision {cost_rows[0]['PR_AUC']:.4f}, INR {cost_rows[0]['INR_1000']:.2f} per 1,000 orders."
chosen, default = cost_rows
saved_cost = default["INR_1000"] - chosen["INR_1000"]
report(
    "partB_cancel_risk",
    "# Which orders warrant a confirmation?",
    f"With a cutoff of **{t:.2f}**, {winner} flagged {chosen['TP']+chosen['FP']:,} of {len(z):,} test orders. "
    f"It caught {chosen['TP']} of the {z.sum()} cancellations. The other {chosen['FP']} alerts went to customers whose orders were completed. "
    "That is a reason to start with a short confirmation message and reserve calls for higher scores.",
    "## Why accuracy gives the wrong impression",
    f"Predicting that every order will go through gives {1-z.mean():.2%} accuracy and catches no cancellations. "
    "ROC-AUC can also look reassuring when most orders go through. Precision tells the support team how often an alert is right, and recall tells it how many cancellations it finds. "
    "The model comparison uses average precision (AP) to summarise the precision–recall curve. Random ranking has the cancellation rate as its baseline.",
    table(
        counts,
        ["Split", "Total", "Completed", "Cancelled", "No-skill AP", "Dummy accuracy"],
    ),
    "## The refund column gives away the answer",
    f"Logistic regression reached ROC-AUC {leaked_auc:.6f} when it could see refunds and actual delivery times. "
    "At checkout, neither is available. The following rules apply to every candidate below.",
    REGISTER,
    "## What class weights change",
    f"At the default cutoff of 0.50, ordinary logistic regression caught {stats[0]['TP']} cancellations. "
    f"Weighting the classes inversely by frequency raised that count to {stats[1]['TP']}, but false alerts rose from {stats[0]['FP']} to {stats[1]['FP']}.",
    table(stats),
    "TN and TP count correct decisions, FP counts false alerts and FN counts missed cancellations. "
    "Precision, recall and F1 calculated from these four counts matched the library values for both fits.",
    "### Five examples from ordinary logistic regression",
    "The probability is the continuous model output. The label changes to 1 at the 0.50 cutoff.",
    table(example, digits=8),
    "## Selecting the classifier",
    "Each model used the same five shuffled, stratified folds. Only the training portion of each fold received synthetic SMOTE examples. "
    "The tree models used all category indicators. Logistic regression used one reference level per field.",
    table(comparison),
    f"{winner} had the highest mean AP. Its lead over {comparison[1]['model']} was {gap:.5f}. "
    f"The fold standard deviation for {winner} was {comparison[0]['PR_SD']:.5f}. "
    + (
        "The two models are effectively tied at this sample size."
        if gap < comparison[0]["PR_SD"]
        else "The lead exceeds one fold standard deviation."
    ),
    "## What changed after pruning?",
    table(trees, ["Tree", "Train AP", "Test AP", "Gap"]),
    f"The unrestricted tree separated its training examples perfectly but reached only {trees[0][2]:.3f} AP on unseen orders. "
    f"Limiting depth to four and requiring at least 50 orders per leaf brought the train–test gap from {trees[0][3]:.4f} to {trees[1][3]:.4f}.",
    f"Both trees passed the root impurity check. Computing 1 − Σp² from the two class shares gave {gini:.10f}, within 1e-9 of the library value.",
    "<details><summary>Pruned tree rules</summary>",
    "Continuous features use standard deviation units. The two leaf counts are completed orders followed by cancellations.",
    "```text\n" + rules + "\n```",
    "</details>",
    "## How much does a false alarm cost?",
    f"One missed cancellation costs ₹120, the same as eight false alerts at ₹15 each. On training orders scored out of fold, the lowest cost was ₹{opt['INR_1000']:,.2f} per 1,000 at {t:.2f}. "
    "The [cost sweep](../experiments/thresholds.csv) covers 0.05 to 0.95 in steps of 0.01. Both cutoffs below were fixed before looking at test results.",
    table(cost_rows, digits=7),
    f"Compared with 0.50, the {t:.2f} cutoff avoided **{default['FP']-chosen['FP']} false alerts** and missed **{chosen['FN']-default['FN']} more cancellations**. "
    f"At the stated prices, the estimated cost fell by ₹{saved_cost:,.2f} per 1,000 orders, to ₹{chosen['INR_1000']:,.2f}. "
    "That trade-off depends on how much a call and a wasted dispatch actually cost.",
    "## Why XGBoost flagged some orders",
    "A positive SHAP value increases the model’s log odds of cancellation. A negative one reduces them. The first table ranks features by the average size of that change, regardless of direction.",
    table(global_shap, ["Feature", "Mean absolute SHAP"]),
    "The next three orders span the range of test scores. Only the largest three contributions appear in the table. "
    "The check adds every contribution to the base value and compares the result with the raw XGBoost margin.",
    table(
        local,
        [
            "Risk",
            "Order",
            "Base",
            "First",
            "Second",
            "Third",
            "Margin",
            "Absolute error",
        ],
        8,
    ),
    "\n".join(explain),
    f"All three errors were below 0.0001. The saved pipeline occupies {path.stat().st_size:,} bytes.",
)
print(summary)
