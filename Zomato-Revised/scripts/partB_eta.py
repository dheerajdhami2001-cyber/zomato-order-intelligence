"""Compare ETA models on the same folds, then score the selected model once."""

import json
import hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (
    KFold,
    train_test_split,
    ParameterGrid,
    ParameterSampler,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    root_mean_squared_error as rmse,
    mean_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from src.features import prepare, INPUTS, REGISTER
from src.report import report, table

Path("experiments").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
train = pd.read_csv("data/train.csv")
version = hashlib.sha256(Path("data/train.csv").read_bytes()).hexdigest()
target = "delivery_time_min"
dev, val = train_test_split(train, test_size=0.2, random_state=42)
base = prepare(train)


def split_arrays(a, b):
    pre = clone(base)
    return (
        pre.fit_transform(a[INPUTS]),
        a[target].to_numpy(),
        pre.transform(b[INPUTS]),
        b[target].to_numpy(),
    )


# Reuse each fold’s fitted preprocessing across all candidate models.
folds = [
    split_arrays(train.iloc[i], train.iloc[j])
    for i, j in KFold(5, shuffle=True, random_state=42).split(train)
]
x, y, v, w = split_arrays(dev, val)
full = base.fit_transform(train[INPUTS])
names = base[-1].get_feature_names_out()
design = np.column_stack([np.ones(len(full)), full])
rank = np.linalg.matrix_rank(design)
assert rank == design.shape[1]
runs = []
models = []


def measure(model, params, note, fitted=None):
    """Record one configuration. Leave test metrics empty until the final fit."""
    scores = [rmse(d, clone(model).fit(a, b).predict(c)) for a, b, c, d in folds]
    fit = fitted if fitted is not None else clone(model).fit(x, y)
    row = dict(
        run_id=f"R{len(runs)+1:03}",
        model=type(model).__name__,
        data_version=version,
        params_json=json.dumps(params, sort_keys=True),
        cv_rmse_mean=np.mean(scores),
        cv_rmse_std=np.std(scores),
        val_rmse=rmse(w, fit.predict(v)),
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes=note,
    )
    runs.append(row)
    models.append(model)
    return row["cv_rmse_mean"]


measure(LinearRegression(), {}, "OLS")
ols = LinearRegression().fit(full, train[target])
enc = base[-1].named_transformers_["cat"][-1]
references = dict(
    zip(base[-1].transformers_[1][2], (cats[0] for cats in enc.categories_))
)
coefs = []
for idx in np.argsort(-abs(ols.coef_))[:3]:
    feature = names[idx]
    unit = next(
        (
            f"versus {ref}"
            for k, ref in references.items()
            if feature.startswith(k + "_")
        ),
        "per standard deviation",
    )
    coefs.append([feature, ols.coef_[idx], unit])
ks = [
    [k, measure(KNeighborsRegressor(n_neighbors=k), {"n_neighbors": k}, "Odd k grid")]
    for k in range(3, 32, 2)
]
penalties = []
for family in [Ridge, Lasso, ElasticNet]:
    for args in ParameterGrid({"alpha": np.logspace(-5, 1, 9)}):
        score = measure(family(**args), args, "Exhaustive penalty grid")
        penalties.append([family.__name__, args["alpha"], score])
grid = pd.DataFrame(penalties, columns=["family", "alpha", "CV RMSE"])
best = grid.loc[grid.groupby("family")["CV RMSE"].idxmin()]
lasso = Lasso(alpha=best.loc[best.family == "Lasso", "alpha"].iloc[0]).fit(
    full, train[target]
)
zero = names[lasso.coef_ == 0]
rf_args = dict(
    n_estimators=100, min_samples_leaf=8, random_state=42, oob_score=True, n_jobs=2
)
rf = RandomForestRegressor(**rf_args).fit(x, y)
measure(clone(rf), rf_args, "OOB comparison", rf)
permutation = permutation_importance(
    rf, v, w, n_repeats=4, random_state=42, scoring="neg_root_mean_squared_error"
)


def top(values):
    return [[names[i], values[i]] for i in np.argsort(-values)[:5]]


common = dict(
    n_jobs=2, random_state=42, max_depth=4, learning_rate=0.08, n_estimators=500
)
stopped = XGBRegressor(**common, early_stopping_rounds=15).fit(
    x, y, eval_set=[(v, w)], verbose=False
)
rounds = dict(common, n_estimators=stopped.best_iteration + 1)
measure(
    XGBRegressor(**rounds),
    rounds,
    "Fixed rounds after validation stopping at patience 15, cap 500",
    stopped,
)
space = dict(
    max_depth=[2, 3, 4, 5],
    learning_rate=[0.04, 0.08, 0.15],
    subsample=[0.75, 1.0],
    n_estimators=[60, 100, 150],
)
for params in ParameterSampler(space, n_iter=20, random_state=42):
    params.update(n_jobs=2, random_state=42)
    measure(XGBRegressor(**params), params, "Random search")

winner = np.argmin([r["cv_rmse_mean"] for r in runs])
final = Pipeline(base.steps + [("model", clone(models[winner]))]).fit(
    train[INPUTS], train[target]
)
path = Path("models/eta_pipeline.joblib")
joblib.dump(final, path, compress=3)
assert path.stat().st_size < 25_000_000
test = pd.read_csv("data/test.csv")
pred = joblib.load(path).predict(test[INPUTS])
truth = test[target]
baseline = rmse(truth, np.full(len(test), train[target].mean()))
error = truth - pred
row = dict(
    runs[winner],
    run_id="FINAL",
    test_rmse=rmse(truth, pred),
    test_mae=mean_absolute_error(truth, pred),
    test_r2=r2_score(truth, pred),
    notes="Lowest CV RMSE, refit on all training rows",
)
pd.DataFrame(runs + [row]).to_csv("experiments/experiment_log.csv", index=False)
gain = 100 * (1 - row["test_rmse"] / baseline)
bands = (
    pd.cut(test.distance_km, [0, 3, 7, np.inf], labels=["short", "medium", "long"])
    .astype(object)
    .fillna("distance missing")
)


def segments(groups):
    return [
        [name, len(e), np.sqrt(np.mean(e**2)), e.std()]
        for name, e in error.groupby(groups)
    ]


city_rows = segments(test.city)
by_band = {r[0]: r for r in segments(bands)}
band_rows = [by_band[key] for key in ("short", "medium", "long", "distance missing")]
missing = by_band["distance missing"]
known_rmse = np.sqrt(np.mean(error[test.distance_km.notna()] ** 2))
leaders = (
    pd.DataFrame(runs)
    .sort_values("cv_rmse_mean")
    .drop_duplicates("model")[["model", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]]
)
headers = ["Segment", "Orders", "RMSE (min)", "Residual SD (min)"]
summary = f"{row['model']} achieves {row['test_rmse']:.3f} minutes RMSE versus {baseline:.3f} for the training mean. Reduction {gain:.2f}%."
report(
    "partB_eta_model",
    "# How close is the delivery estimate?",
    f"On {len(test):,} test orders, the {row['model']} estimate was off by **{row['test_mae']:.2f} minutes on average** in either direction. "
    f"The largest errors came from the {missing[1]} orders with no recorded distance. Their RMSE was {missing[2]:.2f} minutes, compared with {known_rmse:.2f} when distance was available.",
    "## What counts as an improvement?",
    "The regression target is `delivery_time_min`. A simple starting point is to show every customer the average delivery time from the training set. "
    "Root mean squared error (RMSE) gives extra weight to large misses and keeps the result in minutes.",
    f"The baseline RMSE was {baseline:.3f} minutes. A 30% improvement required a score of {baseline*.7:.3f} or less. "
    f"The final test RMSE was **{row['test_rmse']:.3f}**, a {gain:.2f}% reduction. Test R² was {row['test_r2']:.4f}.",
    "## Information available at checkout",
    REGISTER,
    "Each restaurant’s order count comes from the training split. The lookup uses no outcome labels, stays fixed across folds and returns zero for a new restaurant. "
    "Each fold learns its own medians, modes, scaling and category levels. Dropping one category per field keeps the linear coefficients identifiable.",
    f"The design matrix, including the intercept, has rank {rank} across {design.shape[1]} columns.",
    "## Model selection",
    f"All {len(runs)} trials used the same five shuffled folds. The table shows the best run in each family, ranked by mean cross-validation RMSE. "
    "The validation column comes from the same 80/20 split of the training data throughout. Only the selected model was refitted on the entire training set for final testing.",
    table(
        leaders.rename(
            columns={
                "model": "Model",
                "cv_rmse_mean": "Mean CV RMSE",
                "cv_rmse_std": "Fold SD",
                "val_rmse": "Validation RMSE",
            }
        ),
        digits=6,
    ),
    f"The winning settings were `{row['params_json']}`. The full search and the single FINAL row are in [the experiment log](../experiments/experiment_log.csv).",
    "## What the linear model learned",
    table(coefs, ["Term", "Change in minutes", "Comparison"]),
    "Clear weather is the reference. The two weather coefficients describe the difference at a fixed value of the rain–distance interaction. "
    "The distance coefficient is the change for one training standard deviation of distance. The model also has a separate distance term for wet weather, so the effect of rain depends on the length of the trip.",
    "### Nearest neighbours",
    f"The best result came from {min(ks,key=lambda r:r[1])[0]} neighbours. All numeric inputs were scaled before measuring distance.",
    table(ks, ["Neighbours", "CV RMSE"]),
    "### Regularisation",
    table(best),
    f"Lasso set {len(zero)} coefficients to zero. Its absolute-value penalty has a corner at zero, which lets the optimiser drop a term entirely. "
    "Ridge applies a smooth squared penalty and usually leaves a small coefficient. For a dummy variable, zero means the fitted difference from the reference category is zero.",
    "Terms removed by Lasso include "
    + ", ".join(f"`{feature}`" for feature in zero)
    + ".",
    "<details><summary>All penalty strengths and cross-validation scores</summary>",
    table(grid),
    "</details>",
    "### Tree models",
    f"The random forest scored {rf.oob_score_:.4f} R² on out-of-bag predictions and {rf.score(v,w):.4f} on validation. "
    f"XGBoost reached its best validation result at iteration {stopped.best_iteration} (counting from zero). "
    "Early stopping ran only on the validation split. That split overlaps the training folds, so the cross-validation estimate for the resulting fixed round count may be optimistic. The random search compared 20 more XGBoost settings.",
    table(top(rf.feature_importances_), ["Feature", "Share of impurity reduction"]),
    table(
        top(permutation.importances_mean),
        ["Feature", "RMSE increase after shuffling (min)"],
    ),
    "Both rankings put distance first. The first measure credits features used in splits. The second measures the damage when a feature is shuffled. A correlated feature can still carry some of the same information.",
    "## Where the estimate misses",
    f"Subtracting the estimate from the actual time gives a mean residual of {error.mean():.4f} minutes and a sample standard deviation of {error.std():.4f}. "
    "Early and late deliveries can cancel each other out in the mean.",
    table(city_rows, headers),
    "Short trips cover up to 3 km, medium trips more than 3 km through 7 km, and long trips over 7 km. Orders without distance have their own row.",
    table(band_rows, headers),
    f"Residual spread rises from {by_band['short'][3]:.2f} minutes on short trips to {by_band['long'][3]:.2f} on long ones. "
    "When a distance is missing, the pipeline substitutes the training median. A nearby delivery and a long trip can then look alike. "
    "The app should ask for a location check before promising a narrow delivery window. The restaurant average also misses sudden kitchen delays.",
    "## Saved pipeline",
    f"`{path}` · {path.stat().st_size:,} bytes. Load only files from a trusted source.",
    f"SHA-256 `{hashlib.sha256(path.read_bytes()).hexdigest()}`",
)
print(summary)
