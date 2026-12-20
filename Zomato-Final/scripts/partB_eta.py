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
band_rows = segments(bands)
spread = {a: d for a, b, c, d in band_rows}
trend = (
    "increases"
    if spread["short"] < spread["medium"] < spread["long"]
    else "does not increase monotonically"
)
headers = ["Segment", "Orders", "RMSE (min)", "Residual SD (min)"]
summary = f"{row['model']} achieves {row['test_rmse']:.3f} minutes RMSE versus {baseline:.3f} for the training mean. Reduction {gain:.2f}%."
report(
    "partB_eta_model",
    "# Predicting delivery time at checkout",
    "Estimate delivery_time_min by regression. A constant prediction of the training mean is the baseline. "
    "Success requires a reduction of at least 30% in test root mean squared error.",
    summary
    + f" Target {'met' if gain>=30 else 'missed'}. Mean absolute error is {row['test_mae']:.3f} minutes per order. Test R² is {row['test_r2']:.4f}.",
    "## Availability and validation",
    REGISTER,
    "Training frequencies use no labels and are fixed for all folds. Unknown restaurants receive zero. "
    "Each fold fits its own medians, modes, numeric scaling and categories. The wet-distance interaction, "
    "basket bands and hour terms use fixed definitions. The first category is dropped to avoid collinearity with the intercept.",
    f"Rank including intercept {rank}/{design.shape[1]}. Each candidate uses the same five shuffled folds. "
    "A separate fixed 80/20 split within training supplies all validation scores and sets the boosting round count. "
    "The fixed-round CV result for this candidate can be optimistic because its stopping split overlaps the folds. "
    "The lowest mean CV RMSE selects the configuration before the test set is opened.",
    f"Chosen parameters {row['params_json']}. CV RMSE {row['cv_rmse_mean']:.4f}, validation RMSE {row['val_rmse']:.4f}.",
    "## Largest adjusted linear associations",
    table(coefs, ["Term", "Change in minutes", "Contrast"]),
    "Other design columns are held fixed. These coefficients describe associations, including the separately modelled wet-distance term.",
    f"## Neighbours · best k = {min(ks,key=lambda r:r[1])[0]}",
    table(ks, ["k", "CV RMSE"]),
    "## Exhaustive search",
    table(grid),
    "### Lowest errors",
    table(best),
    f"Lasso gives {len(zero)} zeros ({', '.join(zero) or 'none'}). The L1 penalty has a corner at zero, allowing exact exclusion. "
    "Ridge shrinks smoothly and rarely reaches zero. A zero dummy gives the reference category the same fitted effect.",
    "## Trees",
    f"Forest OOB R² {rf.oob_score_:.4f} versus validation R² {rf.score(v,w):.4f}. "
    f"XGBoost best iteration {stopped.best_iteration} (zero based). The random search covers 20 further configurations.",
    table(top(rf.feature_importances_), ["Feature", "Impurity share"]),
    table(top(permutation.importances_mean), ["Feature", "Permutation RMSE increase"]),
    "Impurity rewards frequent useful splits. Permuting one of two correlated predictors can have little impact if the other still carries the signal.",
    "## Held-out errors",
    f"Mean actual minus predicted {error.mean():.4f} minutes, sample SD {error.std():.4f}. "
    "Distance cutoffs are ≤3 km, over 3 through 7 km, and over 7 km.",
    table(city_rows, headers),
    table(band_rows, headers),
    f"Spread {trend} across the known distances. The largest band RMSE occurs for {max(band_rows,key=lambda r:r[2])[0]} orders. "
    "Show a wider time range when location data are incomplete. Historical kitchen averages miss current delays, and synthetic traffic patterns may differ from live orders.",
    f"Saved {path} ({path.stat().st_size} bytes). SHA-256 `{hashlib.sha256(path.read_bytes()).hexdigest()}`. Never load untrusted model files.",
)
print(summary)
