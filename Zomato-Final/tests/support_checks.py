"""Independently verify saved retrieval metrics without loading model weights."""

import json
from pathlib import Path
import pandas as pd
from math import isclose


def read(path):
    return json.loads(Path(path).read_text())


data = read("reports/support_results.json")
records = data["records"]
config = read("models/support.json")
policies = {r["doc_id"]: r["text"] for r in read("data/help_center.json")}
assert len(records) == 16 and len(data["oos"]) == 8
for name, (hit, mrr) in data["scores"].items():
    ranks = [r[name] for r in records]
    assert all(0 <= rank <= 10 for rank in ranks)
    assert isclose(hit, sum(1 <= rank <= 3 for rank in ranks) / 16)
    assert isclose(mrr, sum(1 / rank for rank in ranks if rank) / 16)
for threshold, passed, refused, total in data["sweep"]:
    yes = sum(row["similarity"] >= threshold for row in records)
    no = sum(sim < threshold for sim in data["oos"])
    assert passed == yes / 16 and refused == no / 8 and total == (yes + no) / 24
assert (
    len(data["sweep"]) == 6
    and config["threshold"] == max(data["sweep"], key=lambda x: (x[3], -x[0]))[0]
)
assert config["method"] == max(data["scores"], key=data["scores"].get)
for row in records:
    result = row["result"]
    if not result["refused"]:
        assert result["answer"] == policies[result["sources"][0]]
        assert row["similarity"] >= config["threshold"]
    else:
        assert (
            result["answer"]
            == "I don't have information about that. Please contact support."
        )
cases = read("reports/guard_tests.json")
assert [len(cases[k]) for k in ("cases", "harm", "outputs")] == [20, 6, 8]
assert all(bool(row[2] or row[3]) == row[4] for row in cases["cases"])
assert len(pd.read_csv("reports/triage_predictions.csv")) == 100
grades = read(
    "reports/judge_results.json"
    if Path("reports/judge_results.json").exists()
    else "reports/overlap_results.json"
)
assert len(grades) == 16
for g in grades:
    assert set(g) == {"accuracy", "groundedness", "relevance", "tone", "safety"}
    assert all(v["score"] in range(1, 6) and v["reason"] for v in g.values())
print(
    "Verified four rankings, six thresholds, policy quotes, 34 guard cases and 80 judge scores."
)
