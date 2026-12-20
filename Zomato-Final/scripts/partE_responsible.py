"""Held-out diagnostics and customer safeguards for the two saved models."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
from src.features import INPUTS
from src.report import table, report
from src.risk import metrics
from mlops.drift import drift_tables


def privacy():
    identifiers = {"order_id", "restaurant_id", "customer_id", "user_id", "ticket_id"}
    indirect = {
        "order_ts",
        "city",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "items",
        "rider_load",
        "delivery_time_min",
        "monthly_orders",
        "avg_order_value_inr",
        "promo_share",
        "late_night_share",
        "payment_mode",
        "weather",
        "avg_prep_min",
        "rating",
        "cuisine",
        "price_tier",
    }
    rows = []
    files = [
        "orders",
        "customers",
        "restaurants",
        "tickets",
        "interactions",
        "anomaly_truth",
        "help_center",
        "golden_set",
    ]
    for name in files:
        file = Path(
            "data",
            name + (".json" if name in ["help_center", "golden_set"] else ".csv"),
        )
        if file.suffix == ".csv":
            columns = pd.read_csv(file, nrows=0).columns
        else:
            columns = sorted(
                set().union(*(x.keys() for x in json.loads(file.read_text())))
            )
        for col in columns:
            if col in identifiers:
                category = "Direct identifier"
                why = "Unique lookup key for a person, business or record."
            elif col == "text" and name == "tickets":
                category = "Direct identifier"
                why = "Free text could include names or contact details."
            elif col in indirect:
                category = "Quasi-identifier"
                why = "Can help link records in combination with other fields."
            else:
                category = "Non-identifying"
                why = "Synthetic category, outcome or public policy content."
            rows.append([file.name, col, category, why])
    return table(rows, ["File", "Column or key", "Classification", "Reason"])


def oversight(sweep, t, test, prob):
    # Escalate when the out-of-fold precision first reaches 30% above the cost optimum.
    upper = sweep.loc[
        (sweep.threshold > t) & (sweep.precision >= 0.30), "threshold"
    ].min()
    assert np.isfinite(upper)
    rows = []
    for label, mask, action in [
        (f"Below {t:.2f}", prob < t, "No action"),
        (
            f"{t:.2f} to below {upper:.2f}",
            (prob >= t) & (prob < upper),
            "Proactive confirmation message",
        ),
        (f"{upper:.2f} and above", prob >= upper, "Human support call"),
    ]:
        count = mask.sum()
        missed = int(test.cancelled[mask].sum()) if action == "No action" else 0
        false = int((test.cancelled[mask] == 0).sum()) if action != "No action" else 0
        rows.append(
            [
                label,
                action,
                count,
                1000 * count / len(test),
                missed,
                false,
                1000 * (120 * missed + 15 * false) / len(test),
            ]
        )
    assert sum(r[2] for r in rows) == len(test)
    return table(
        rows,
        [
            "Risk score",
            "Action",
            "Orders",
            "Per 1,000",
            "Missed",
            "False alerts",
            "INR per 1,000",
        ],
        7,
    )


def city_metrics(test, pred, prob, t):
    eta, risk = [], []
    for name, group in test.groupby("city"):
        i = group.index.to_numpy()
        y = group.cancelled.to_numpy()
        scores = metrics(y, prob[i], t)
        risk.append(
            [
                name,
                len(i),
                int(y.sum()),
                (prob[i] >= t).mean(),
                scores["recall"],
                scores["FP"] / (scores["FP"] + scores["TN"]),
                scores["precision"],
                scores["PR_AUC"],
            ]
        )
        eta.append(
            [
                name,
                len(i),
                root_mean_squared_error(group.delivery_time_min, pred[i]),
                mean_absolute_error(group.delivery_time_min, pred[i]),
            ]
        )
    return (
        pd.DataFrame(eta, columns=["City", "Orders", "RMSE", "MAE"]),
        pd.DataFrame(
            risk,
            columns=[
                "City",
                "Orders",
                "Positives",
                "Selection",
                "TPR",
                "FPR",
                "Precision",
                "AP",
            ],
        ),
    )


def write_doc(slug, *parts):
    path = Path("docs", slug + ".md")
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n\n".join(parts) + "\n")


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    pred = joblib.load("models/eta_pipeline.joblib").predict(test[INPUTS])
    prob = joblib.load("models/cancel_pipeline.joblib").predict_proba(test[INPUTS])[
        :, 1
    ]
    config = json.loads(Path("models/cancel_threshold.json").read_text())
    t = config["threshold"]
    score = metrics(test.cancelled, prob, t)
    sweep = pd.read_csv("experiments/thresholds.csv")
    assert t == sweep.loc[sweep.INR_1000.idxmin(), "threshold"]
    eta, risk = city_metrics(test, pred, prob, t)
    parity = risk.Selection.max() - risk.Selection.min()
    opportunity = risk.TPR.max() - risk.TPR.min()
    ratio = risk.Selection.min() / risk.Selection.max()
    fairness = (
        f"At {t:.2f}, the demographic parity difference is **{parity:.4f}** and the equal opportunity difference is **{opportunity:.4f}**. "
        f"The lowest selection rate is in {risk.loc[risk.Selection.idxmin(),'City']} and the highest in {risk.loc[risk.Selection.idxmax(),'City']}. "
        f"Their ratio is **{ratio:.4f}**, which {'triggers' if ratio<.8 else 'does not trigger'} the 0.80 review rule. "
        f"Each city contributes only {risk.Positives.min()} to {risk.Positives.max()} cancellations, so a handful of cases can change recall substantially. "
        "Review missed cases across cities and collect more examples in the least represented groups before recalibrating. This takes longer and uses review capacity, but limits overreaction to a noisy split."
    )
    normal, shifted, change = drift_tables(train, test)
    eta_text = f"Test RMSE {root_mean_squared_error(test.delivery_time_min,pred):.3f} minutes. Mean absolute error {mean_absolute_error(test.delivery_time_min,pred):.3f} minutes."
    risk_text = (
        f"At the fixed score cutoff of {t:.2f}, test average precision is {score['PR_AUC']:.4f}, recall {score['recall']:.2%} and precision {score['precision']:.2%}. "
        f"The assumed cost is INR {score['INR_1000']:,.2f} per 1,000 orders."
    )
    source = f"Both figures and segment checks use {len(test):,} held-out orders. Training used {len(train):,} synthetic orders from January through April 2026 in five cities, stratified by cancellation. "
    write_doc(
        "model_card_eta",
        "# Delivery-time estimate · 1.0.0",
        "## Intended use",
        "Lasso estimates delivery minutes at checkout. Use a time range in customer messages and reserve live dispatch decisions for staff.",
        "## Data and evaluation",
        source + eta_text,
        table(eta),
        "## Limits and safeguards",
        "A missing distance forces a training-median estimate, which can badly understate a long journey. The model assumes a live rider workload and a historical restaurant average. "
        "It cannot anticipate local traffic disruptions. Compare errors by city and never use estimates to penalise a rider.",
    )
    write_doc(
        "model_card_cancel_risk",
        "# Cancellation risk · 1.0.0",
        "## Intended use",
        f"{config['model']} prioritises optional order confirmations. A flag does not authorise refusal or cancellation.",
        "## Data and evaluation",
        source + risk_text,
        table(risk),
        "## Limits and safeguards",
        fairness,
        "Class weighting helps find cancellations but can distort the probability scale. A score of 0.70 does not establish a 70% chance of cancellation. "
        "Allow customers to decline contact and monitor repeated false alarms. Future policies and refund behaviour may differ from the synthetic generator.",
    )
    write_doc(
        "decisions",
        "# Engineering decisions",
        table(
            [
                [
                    "Repeated restaurant IDs",
                    "A restaurant may be new at prediction time.",
                    "Freeze training counts in each saved pipeline.",
                    "An unseen restaurant receives count zero. Other missing attributes use training defaults.",
                ],
                [
                    "Limited evidence at checkout",
                    "Actual cooking time and refunds arrive later.",
                    "Use the historical preparation average and exclude outcome fields.",
                    "Current delays can remain hidden until dispatch.",
                ],
                [
                    "Unequal error costs",
                    "A missed cancellation costs eight false flags.",
                    "Choose the cutoff on training out-of-fold probabilities.",
                    "More completed orders receive optional checks.",
                ],
                [
                    "Short policy documents",
                    "Splitting can separate a restriction from its exception.",
                    "Index one document with its ID per chunk.",
                    "Wrong retrieval can still return an irrelevant full sentence.",
                ],
            ],
            ["Decision", "Context", "Choice", "Consequence"],
        ),
        "## Risk register",
        table(
            [
                [
                    "Data drift",
                    "Sustained PSI above 0.2",
                    "Data owner",
                    "Check source changes and rerun validation.",
                ],
                [
                    "Excessive calls",
                    "Selection ratio below 0.8",
                    "Operations",
                    "Review false alarms before changing contact rules.",
                ],
                [
                    "Irrelevant policy",
                    "Wrong support citation",
                    "Support lead",
                    "Escalate disputed answers and expand evaluation examples.",
                ],
                [
                    "Sensitive text",
                    "Raw payload in logs",
                    "Service owner",
                    "Restrict log fields and remove affected exports.",
                ],
            ],
            ["Risk", "Signal", "Owner", "Response"],
        ),
    )
    report(
        "partE_serving_and_responsible_ai",
        "# Serving and responsible use",
        "## Release decision",
        eta_text + " " + risk_text,
        "The service accepts checkout fields and calls the two saved pipelines. The first step fixes restaurant frequency counts, so scoring a single order uses the same definitions as offline scoring. "
        "The release checks and example requests are recorded in docs/verification_log.md. Passing these checks on synthetic orders does not establish readiness for real customers.",
        "## Drift relative to the training split",
        "The numeric comparisons exclude missing values. Quantile edges come from training, duplicate cuts are removed and the outer bins include new extremes. "
        "An empty bin receives a share of 0.0001. PSI sums (actual share − reference share) × ln(actual share / reference share). "
        "A single promotion bin cannot capture shifts in the proportion using offers, so the KS statistic is worth checking separately. "
        f"Missing weather is a fourth category with {train.weather.isna().sum()} training and {test.weather.isna().sum()} test rows. The other categories are clear, rain and heavy rain.",
        "### Unchanged test set",
        table(normal, digits=7),
        "### Simulated shift",
        f"Every known distance increases by 4 km. Sampling from all other weather categories, including missing values, reassigns {change} orders with seed 42. Heavy rain rises from {test.weather.eq('heavy_rain').sum()} to {round(.25*len(test))}.",
        table(shifted, digits=7),
        "PSI below 0.10 means no drift, 0.10 through 0.20 calls for monitoring, and above 0.20 indicates significant drift.",
        "### Retraining rule",
        "If PSI stays above 0.20 in two consecutive weekly windows, check collection errors and measure performance once labels arrive. Retrain on recent validated data when performance falls below a release gate, and deploy only after the replacement passes the same quality and fairness review.",
        "## City-level cancellation checks",
        "Selection is the share flagged. TPR is the share of cancellations found, FPR the share of completed orders flagged, and precision the share of flags that cancelled. AP is average precision.",
        table(risk, digits=6),
        fairness,
        "## Contact policy",
        oversight(sweep, t, test, prob),
        "The first cutoff minimises training out-of-fold cost. The call cutoff is the first higher threshold reaching 30% precision in that same sweep, a proposed limit on staff workload. "
        "Volumes use held-out frequencies. The cost proxy assigns INR 120 per missed event and INR 15 per false flag in either contact band. Separate message and staffing prices were unavailable. "
        "An agent checks the order before taking action. No score automatically cancels an order.",
        "## Privacy review",
        "This table treats the synthetic columns as if they appeared in an operational system. Unique lookup keys receive conservative treatment. A policy document ID identifies public text, not a customer.",
        privacy(),
        "Pseudonymisation replaces identity fields with substitutes that can still be linked with additional information. Anonymisation removes the realistic ability to link a record back to an individual. "
        "The prediction logs omit customer, order and restaurant IDs because aggregate counts and latency checks do not need them. Restrict access even to these logs because exact timestamps can sometimes be linked to external events.",
    )
    print(
        f"Drift and fairness checked across {len(risk)} cities. Selection ratio {ratio:.4f}."
    )


if __name__ == "__main__":
    main()
