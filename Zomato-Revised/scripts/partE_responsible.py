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
    reasons = {
        "order_id": "Links the order to a transaction and any refund.",
        "restaurant_id": "Looks up a specific restaurant.",
        "customer_id": "Links repeated orders to one account.",
        "user_id": "Links a person’s ratings within the separate panel.",
        "ticket_id": "Retrieves an individual support conversation.",
        "order_ts": "An exact time can match a payment receipt.",
        "city": "Narrows the set of possible customers.",
        "order_value_inr": "A time and amount can match a payment.",
        "distance_km": "Distance from a known restaurant narrows the delivery area.",
        "prep_time_min": "Can match a kitchen dispatch record.",
        "items": "Can help match a particular basket to a receipt.",
        "rider_load": "Can match a dispatch shift when combined with time.",
        "delivery_time_min": "Can help match pickup and arrival records.",
        "monthly_orders": "Can distinguish a very frequent buyer.",
        "avg_order_value_inr": "Spending patterns can help identify repeat customers.",
        "promo_share": "Can be linked with other purchasing habits.",
        "late_night_share": "Describes a customer’s ordering routine.",
        "payment_mode": "Narrows a search in transaction records.",
        "weather": "A local weather event can narrow the ordering period.",
        "avg_prep_min": "May help distinguish restaurants with similar menus.",
        "rating": "A rating history or venue score can be matched elsewhere.",
        "cuisine": "Narrows the choice of restaurants in a city.",
        "price_tier": "Helps distinguish venues when paired with cuisine.",
        "doc_id": "Identifies a policy document.",
        "expected_doc_id": "Names the reference policy for a test question.",
        "category": "A routing label shared by many tickets.",
        "question": "A scripted question with no account details.",
        "text": "A fictional policy statement.",
        "cancelled": "A binary outcome shared across orders.",
        "promo_used": "Indicates whether a discount applied.",
        "refund_issued": "A binary outcome with no payment reference.",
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
                why = reasons[col]
            elif col == "text" and name == "tickets":
                category = "Direct identifier"
                why = "Free text could include names or contact details."
            elif col in indirect:
                category = "Quasi-identifier"
                why = reasons[col]
            else:
                category = "Non-identifying"
                why = reasons[col]
            rows.append([file.name, col, category, why])
    return table(rows, ["File", "Column or key", "Classification", "Reason"])


def oversight(sweep, t, test, prob):
    # Above the cost optimum, use the first cutoff where precision reaches 30%.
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
    low = risk.loc[risk.Selection.idxmin()]
    high = risk.loc[risk.Selection.idxmax()]
    fairness = (
        f"At the same cutoff of {t:.2f}, the model flagged {low.Selection:.2%} of orders in {low.City} and {high.Selection:.2%} in {high.City}. "
        f"The difference in selection rates (demographic parity gap) was {parity:.4f}. The difference between the highest and lowest recall (equal opportunity gap) was {opportunity:.4f}. "
        f"The ratio of the lowest to highest selection rate was **{ratio:.4f}**, just {'below' if ratio<.8 else 'above'} the 0.80 review threshold. "
        f"With only {risk.Positives.min()} to {risk.Positives.max()} cancellations per city, one extra correct flag can move recall by as much as {100/risk.Positives.min():.1f} percentage points. "
        "Review false alarms and missed cancellations in each city over a longer period before changing the cutoff. That takes more staff time but reduces the risk of acting on a noisy result."
    )
    normal, shifted, change = drift_tables(train, test)
    eta_text = f"The average absolute error was {mean_absolute_error(test.delivery_time_min,pred):.3f} minutes. RMSE was {root_mean_squared_error(test.delivery_time_min,pred):.3f} minutes."
    risk_text = (
        f"At the fixed score cutoff of {t:.2f}, test average precision is {score['PR_AUC']:.4f}, recall {score['recall']:.2%} and precision {score['precision']:.2%}. "
        f"The assumed cost is INR {score['INR_1000']:,.2f} per 1,000 orders."
    )
    source = f"The dataset covers five cities from January to April 2026. The split preserved the cancellation rate across {len(train):,} synthetic training orders and {len(test):,} test orders. "
    write_doc(
        "model_card_eta",
        "# Delivery-time estimate · 1.0.0",
        "## Intended use",
        "Lasso estimates delivery time at checkout. The app can show customers a range and update it when the restaurant or rider reports a delay.",
        "## Data and evaluation",
        source + eta_text,
        table(eta),
        f"The highest city RMSE was {eta.RMSE.max():.2f} minutes in {eta.loc[eta.RMSE.idxmax(),'City']}. "
        f"The clearest warning comes from the {test.distance_km.isna().sum()} test orders without a distance. "
        f"Their RMSE was {root_mean_squared_error(test.loc[test.distance_km.isna(),'delivery_time_min'],pred[test.distance_km.isna()]):.2f} minutes.",
        "## Limits and safeguards",
        "The model fills a missing distance with the training median. That can make a long journey look short. The estimate also depends on an up-to-date rider workload and the restaurant’s past preparation times. "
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
                    "Restaurant history",
                    "A new restaurant may have no previous orders.",
                    "Store the training counts with each model.",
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
                    "A missed cancellation costs as much as eight unnecessary calls.",
                    "Choose the cutoff on training out-of-fold probabilities.",
                    "Some customers will be contacted even though they intended to complete the order.",
                ],
                [
                    "Short policy documents",
                    "Splitting can separate a restriction from its exception.",
                    "Index one document with its ID per chunk.",
                    "Customers see the full condition, even if search chose the wrong policy.",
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
        "## What the checks establish",
        "The order models passed the release checks for this synthetic dataset. The support assistant needs a separate review before it can make refund promises. It quoted the wrong cancellation rule in the [support evaluation](partD_support_assistant.md).",
        eta_text + " " + risk_text,
        "Each saved pipeline carries the restaurant counts from training. This keeps an order’s score independent of which other orders arrive in the same request. "
        "The [verification log](../docs/verification_log.md) shows where the API matched the saved models and what happened when a training column was deliberately set to a constant.",
        "## Would monitoring catch a change in the orders?",
        f"The largest population stability index (PSI) in the unchanged test set was {normal.PSI.max():.4f}. "
        f"After the simulated change, distance reached {shifted.set_index('Variable').loc['distance_km','PSI']:.3f} and weather reached {shifted.set_index('Variable').loc['weather','PSI']:.3f}. "
        "Both changes crossed the alert threshold of 0.20.",
        "The Kolmogorov–Smirnov (KS) test compares each numeric distribution after dropping missing values. PSI uses training deciles, merges duplicate boundaries and puts new extremes in the outer bins. "
        "An empty bin receives a share of 0.0001. PSI sums (actual share − reference share) × ln(actual share / reference share). "
        "The binary promotion flag collapses into one bin, giving zero PSI even if offer usage changes. The KS column provides a second check. "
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
        "## Who gets a message or a call?",
        f"On the test set, {score['FP']} of the {score['FP']+score['TP']} flagged customers completed their orders. Calling every one of them would create a lot of unnecessary work. "
        "The following policy reserves calls for the orders with the highest scores.",
        oversight(sweep, t, test, prob),
        "The first cutoff minimises cost on out-of-fold training predictions. The second is the first higher cutoff at which at least 30% of flags were correct. This proposed rule aims to keep the call list manageable. "
        "The volumes reflect the test orders. The cost calculation uses ₹120 per missed cancellation and ₹15 for each false alert. It treats messages and calls alike because separate prices were unavailable. "
        "An agent checks the order before taking action. No score automatically cancels an order.",
        "## Privacy review",
        "The table considers how each field could be used if these orders were real. An order number can lead directly to a transaction. A policy code points only to a document.",
        privacy(),
        "Pseudonymisation replaces identity fields with substitutes that can still be linked with additional information. Anonymisation removes the realistic ability to link a record back to an individual. "
        "The prediction logs omit customer, order and restaurant IDs because aggregate counts and latency checks do not need them. Restrict access even to these logs because exact timestamps can sometimes be linked to external events.",
    )
    print(
        f"Drift and fairness checked across {len(risk)} cities. Selection ratio {ratio:.4f}."
    )


if __name__ == "__main__":
    main()
