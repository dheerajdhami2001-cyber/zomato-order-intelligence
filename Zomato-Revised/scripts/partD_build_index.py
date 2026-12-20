"""Rebuild Chroma and keep the filtered query as a text artifact."""

import json
from pathlib import Path
from app.retrieval import rebuild, collection, dense_scores

rebuild()
count = collection().count()
refund = dense_scores("refund for missing items", "RF")
assert len(refund) == 3 and all(key.startswith("ZPOL-RF-") for key in refund)
Path("reports/index_check.json").write_text(
    json.dumps(dict(count=count, refund=refund), indent=2)
)
print("Policies", count, "Refund category", refund)
