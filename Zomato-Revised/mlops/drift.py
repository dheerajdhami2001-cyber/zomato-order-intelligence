"""Training quantile bins are re-used unchanged in each comparison."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from src.report import table

NUMERIC = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
WEATHER = ["clear", "rain", "heavy_rain", "missing"]


def psi(base, actual):
    p, q = [np.asarray(v, dtype=float) / np.sum(v) for v in (base, actual)]
    p[p == 0] = 1e-4
    q[q == 0] = 1e-4
    return float(((q - p) * np.log(q / p)).sum())


def flag(value):
    return (
        "no drift"
        if value < 0.1
        else ("monitor" if value <= 0.2 else "significant drift")
    )


def compare(reference, current):
    rows = []
    for key in NUMERIC:
        x, y = reference[key].dropna(), current[key].dropna()
        cuts = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
        # Keep observations beyond the reference range in the extreme bins.
        cuts[0], cuts[-1] = -np.inf, np.inf
        base, observed = [np.histogram(v, bins=cuts)[0] for v in (x, y)]
        assert base.sum() == len(x) and observed.sum() == len(y)
        statistic, p = ks_2samp(x, y)
        value = psi(base, observed)
        rows.append(
            [
                key,
                "not a model feature" if key == "prep_time_min" else "input",
                len(cuts) - 1,
                f"{statistic:.6f}",
                f"{p:.5g}",
                value,
                flag(value),
            ]
        )
    counts = [
        d.weather.fillna("missing")
        .value_counts()
        .reindex(WEATHER, fill_value=0)
        .to_numpy()
        for d in (reference, current)
    ]
    value = psi(*counts)
    rows.append(["weather", "input", 4, "—", "—", value, flag(value)])
    return pd.DataFrame(
        rows, columns=["Variable", "Use", "Bins", "KS", "p-value", "PSI", "Decision"]
    )


def drift_tables(train, test):
    shifted = test.copy()
    shifted["distance_km"] += 4
    eligible = shifted.index[shifted.weather.fillna("missing").ne("heavy_rain")]
    change = round(0.25 * len(shifted)) - shifted.weather.eq("heavy_rain").sum()
    selected = np.random.default_rng(42).choice(eligible, int(change), replace=False)
    shifted.loc[selected, "weather"] = "heavy_rain"
    assert shifted.weather.eq("heavy_rain").sum() == round(0.25 * len(shifted))
    normal = compare(train, test)
    stress = compare(train, shifted)
    assert (
        normal.PSI.max() <= 0.2
        and stress.set_index("Variable").loc["distance_km", "PSI"] > 0.2
    )
    return normal, stress, int(change)


if __name__ == "__main__":
    normal, stress, n = drift_tables(
        pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    )
    print(table(normal), table(stress), sep="\n")
    print("Weather rows relabelled", n)
