"""Check saved artifacts without retraining or choosing models."""

import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error, average_precision_score
from src.features import INPUTS, build_features
from src.risk import metrics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


test = pd.read_csv("data/test.csv")
train = pd.read_csv("data/train.csv")
runs = pd.read_csv("experiments/experiment_log.csv")
assert len(runs) >= 12 and runs.data_version.eq(digest("data/train.csv")).all()
final = runs.run_id.eq("FINAL")
assert final.sum() == 1
cols = ["test_rmse", "test_mae", "test_r2"]
assert (
    runs.loc[~final, cols].isna().all().all()
    and runs.loc[final, cols].notna().all().all()
)
assert (
    digest("models/eta_pipeline.joblib")
    in Path("reports/partB_eta_model.md").read_text()
)
eta, risk = [
    joblib.load("models/" + name + "_pipeline.joblib") for name in ["eta", "cancel"]
]
for pipe in [eta, risk]:
    assert pipe.steps[0][0] == "build_features" and pipe[0].func is build_features
    assert (
        pipe[0].kw_args["freq_counts"] == train.restaurant_id.value_counts().to_dict()
    )
    assert len(pipe.predict(test[INPUTS].head())) == 5
for path in Path("models").iterdir():
    assert path.stat().st_size < 25_000_000
pred = eta.predict(test[INPUTS])
rmse = root_mean_squared_error(test.delivery_time_min, pred)
assert np.isclose(rmse, runs.loc[final, "test_rmse"].item())
sweep = pd.read_csv("experiments/thresholds.csv")
assert np.allclose(sweep.threshold, np.arange(5, 96) / 100)
threshold = json.loads(Path("models/cancel_threshold.json").read_text())["threshold"]
assert sweep.loc[sweep.INR_1000.idxmin(), "threshold"] == threshold
prob = risk.predict_proba(test[INPUTS])[:, 1]
stats = metrics(test.cancelled, prob, threshold)
print(
    f"Verified {len(runs)-1} ETA trials and {len(sweep)} thresholds. RMSE {rmse:.3f}, AP {stats['PR_AUC']:.4f}, cost {stats['INR_1000']:.2f} INR per 1,000."
)
