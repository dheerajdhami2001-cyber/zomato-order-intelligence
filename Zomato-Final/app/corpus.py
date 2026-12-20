import json
from pathlib import Path

LABELS = [
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
]


docs = {
    r["doc_id"]: r["text"]
    for r in json.loads(Path("data/help_center.json").read_text())
}
indexed = {k: f"{k}: {v}" for k, v in docs.items()}


def chunks(s, limit=300):
    if len(s) <= limit:
        return [s]
    split = s.rfind(" ", 0, limit + 1)
    if split <= 0:
        split = limit
    return [s[:split]] + chunks(s[split:].lstrip(), limit)
