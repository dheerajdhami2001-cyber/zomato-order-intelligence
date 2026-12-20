"""Release checks. The demo changes an in-memory copy and never writes training data."""

import argparse
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score, root_mean_squared_error
from src.features import INPUTS

EXPECTED_WIDTH = {"eta": 30, "risk": 35}


def data_gate(train, pipes, min_share):
    failures = []
    if set(train.cancelled.unique()) != {0, 1}:
        failures.append("cancelled must contain both binary classes")
    if train.cancelled.value_counts(normalize=True).min() < min_share:
        failures.append("minority share below minimum")
    for name, pipe in pipes.items():
        matrix = pipe[:2].transform(train[INPUTS])
        if matrix.shape[1] != EXPECTED_WIDTH[name]:
            failures.append(name + " feature count mismatch")
        if not np.isfinite(matrix).all():
            failures.append(name + " missing values remain after imputation")
        constants = pipe[1].get_feature_names_out()[np.ptp(matrix, axis=0) == 0]
        if len(constants):
            failures.append(name + " constant features " + ", ".join(constants))
        print(
            f"{name} transformed width {matrix.shape[1]}, expected {EXPECTED_WIDTH[name]}"
        )
    print(
        f"Minority share {train.cancelled.value_counts(normalize=True).min():.4f}, minimum {min_share:.4f}"
    )
    return not failures, failures


def model_gate(train, test, eta, prob):
    failures = []
    baseline = root_mean_squared_error(
        test.delivery_time_min, np.full(len(test), train.delivery_time_min.mean())
    )
    if (
        not np.isfinite(eta).all()
        or root_mean_squared_error(test.delivery_time_min, eta) > 0.7 * baseline
    ):
        failures.append("ETA improvement below 30% or invalid predictions")
    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        failures.append("invalid cancellation probabilities")
    else:
        ap = average_precision_score(test.cancelled, prob)
        print(f"Average precision {ap:.5f}, required {2*test.cancelled.mean():.5f}")
        if ap < 2 * test.cancelled.mean():
            failures.append("average precision below twice prevalence")
    if np.isfinite(eta).all():
        print(
            f"RMSE {root_mean_squared_error(test.delivery_time_min,eta):.4f}, maximum {.7*baseline:.4f}"
        )
    return not failures, failures


def output_gate(eta, labels):
    failures = []
    if not np.isin(labels, [0, 1]).all():
        failures.append("invalid flag")
    if not np.isfinite(eta).all() or not (eta > 0).all():
        failures.append("ETA must be positive and finite")
    return not failures, failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fail-demo", action="store_true")
    parser.add_argument("--min-share", type=float, default=0.05)
    args = parser.parse_args()
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    pipes = {
        "eta": joblib.load("models/eta_pipeline.joblib"),
        "risk": joblib.load("models/cancel_pipeline.joblib"),
    }
    t = json.loads(Path("models/cancel_threshold.json").read_text())["threshold"]
    if args.fail_demo:
        train = train.assign(promo_used=0)
    eta = pipes["eta"].predict(test[INPUTS])
    risk = pipes["risk"].predict_proba(test[INPUTS])[:, 1]
    results = {
        "data": data_gate(train, pipes, args.min_share),
        "model": model_gate(train, test, eta, risk),
        "output": output_gate(eta, (risk >= t).astype(int)),
    }
    for name, (ok, reasons) in results.items():
        print(name, "PASS" if ok else "FAIL", ", ".join(reasons) or "all criteria met")
    return int(any(not ok for ok, reasons in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
