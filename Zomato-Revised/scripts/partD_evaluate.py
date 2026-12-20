import json
from pathlib import Path
import numpy as np
import pandas as pd
from app.retrieval import rankings, dense_scores, docs
from app.support import answer

gold = json.loads(Path("data/golden_set.json").read_text())
unknown = json.loads(Path("data/oos_questions.json").read_text())
records = []
for row in gold:
    ranks, sim = rankings(row["question"])
    expected = row["expected_doc_id"]
    results = {
        method: ids.index(expected) + 1 if expected in ids else 0
        for method, ids in ranks.items()
    }
    records.append(
        dict(
            **row,
            **results,
            similarity=sim,
            top={method: ids[0] if ids else "" for method, ids in ranks.items()}
        )
    )
scores = {}
for method in results:
    r = np.array([row[method] for row in records])
    scores[method] = [
        float(np.mean((r > 0) & (r <= 3))),
        float(np.mean(1 / np.where(r > 0, r, np.inf))),
    ]
method = max(scores, key=scores.get)
oos = [max(dense_scores(q).values()) for q in unknown]
sweep = []
for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    kept = sum(r["similarity"] >= t for r in records)
    refused = sum(s < t for s in oos)
    sweep.append([t, kept / len(records), refused / len(oos), (kept + refused) / 24])
threshold = max(sweep, key=lambda row: row[-1])[0]
config = dict(method=method, threshold=threshold)
Path("models/support.json").write_text(json.dumps(config, indent=2))
print(config, scores, sweep, flush=True)
for i, row in enumerate(records, 1):
    result = answer(row["question"])
    row["result"] = result
    print(i, row["question"], result["answer"], result["guards"], flush=True)
Path("reports/support_results.json").write_text(
    json.dumps(dict(records=records, scores=scores, sweep=sweep, oos=oos), indent=2)
)
