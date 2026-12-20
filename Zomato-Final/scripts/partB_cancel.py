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
    j = top[0]
    distance = (
        "unknown"
        if pd.isna(test.distance_km.iloc[i])
        else f"{test.distance_km.iloc[i]:g} km"
    )
    explain.append(
        f"Order {test.order_id.iloc[i]} has distance {distance}, rider load {test.rider_load.iloc[i]:g} and {test.payment_mode.iloc[i]} payment. "
        f"The strongest signal, {names[j]}, pushes the estimate {'up' if v[j]>0 else 'down'} relative to the model average."
    )
counts = [
    [s, len(v), int((v == 0).sum()), int(v.sum()), v.mean(), 1 - v.mean()]
    for s, v in [("Train", y), ("Test", z)]
]
summary = f"{winner} chosen at {t:.2f}. Test average precision {cost_rows[0]['PR_AUC']:.4f}, INR {cost_rows[0]['INR_1000']:.2f} per 1,000 orders."
report(
    "partB_cancel_risk",
    "# Cancellation risk at checkout",
    summary,
    "A positive means an order was cancelled. Never flagging achieves high accuracy while finding no cancellations. "
    "ROC-AUC can hide the burden of false alarms among many negatives, so PR-AUC here means average precision, with prevalence as the no-skill level.",
    table(
        counts,
        ["Split", "Total", "Completed", "Cancelled", "No-skill AP", "Dummy accuracy"],
    ),
    "## Leakage demonstration",
    REGISTER,
    f"Including refund and realised delivery time in a diagnostic logistic fit gives test ROC-AUC {leaked_auc:.6f}. "
    "A refund often follows a cancellation, so this model has access to the answer and is discarded.",
    "## Default threshold and class balancing",
    table(stats),
    "Confusion cells are true negatives, false positives, false negatives and true positives. "
    "Precision, recall and F1 computed from the cells match the library for both fits. Labels apply a cutoff to the probability.",
    table(example, digits=8),
    "## Stratified five-fold comparison",
    table(comparison),
    "Each candidate used identical shuffled splits. SMOTE ran only during fitting inside the pipeline. "
    "Full one-hot encoding is used for trees and reference levels for logistic models. "
    f"The top two AP means differ by {gap:.5f}, "
    + (
        "less than one leading fold SD. Treat this as a near tie."
        if gap < comparison[0]["PR_SD"]
        else "at least one leading fold SD."
    ),
    "## Decision tree complexity",
    table(trees, ["Tree", "Train AP", "Test AP", "Gap"]),
    f"Pruning changes the gap by {trees[1][3]-trees[0][3]:+.4f}. Root Gini = 1 − Σp² = {gini:.10f}. Both checks pass at 1e-9. "
    "Splits on continuous predictors are in standard deviation units. Leaf weights count completed and cancelled orders respectively.",
    "```text\n" + rules + "\n```",
    "## Cost-based intervention",
    f"Training out-of-fold scores were swept from 0.05 through 0.95 by 0.01. "
    f"At INR 120 per missed cancellation and INR 15 per false alert, the minimum was INR {opt['INR_1000']:.2f} per 1,000 at {t:.2f}. "
    "All 91 operating points are in experiments/thresholds.csv. The following results apply fixed cutoffs on the held-out orders.",
    table(cost_rows),
    "## Explaining the XGBoost candidate",
    "Contributions are changes in log odds for the weighted tree, which may differ from the served model. "
    "The additivity check includes every feature, even where only three are displayed.",
    table(global_shap, ["Term", "Mean absolute SHAP"]),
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
    *explain,
    f"All three additivity checks pass. Saved {path.stat().st_size} bytes.",
)
print(summary)
