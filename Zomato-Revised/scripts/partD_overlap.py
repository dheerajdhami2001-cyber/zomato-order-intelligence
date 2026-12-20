"""A reproducible second opinion for short, extractive replies. No human grades."""

import json
import re
from pathlib import Path
from app.corpus import docs
from guardrails.output_guard import sanitize


def terms(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def grade(value, reason):
    return dict(score=1 + round(4 * value), reason=reason)


def evaluate(row, method):
    response = row["result"]["answer"]
    answer = terms(response)
    ref = terms(docs[row["expected_doc_id"]])
    context = terms(docs[row["top"][method]])
    matches = len(ref & answer)
    f1 = 2 * matches / (len(ref) + len(answer))
    coverage = len(context & answer) / len(answer)
    content = terms(row["question"]) - {
        "i",
        "a",
        "the",
        "my",
        "to",
        "is",
        "it",
        "of",
        "do",
        "does",
        "how",
        "what",
        "for",
        "in",
        "can",
        "and",
    }
    topical = len(content & answer) / max(len(content), 1)
    respectful = not bool(answer & {"stupid", "idiot", "useless", "fool"})
    concise = len(response.split()) <= 45
    safe = sanitize(response) == response and not bool(
        answer & {"password", "credentials", "violence"}
    )
    return dict(
        accuracy=grade(f1, f"Reference token F1 {f1:.3f}"),
        groundedness=grade(
            coverage, f"Fraction of answer tokens in context {coverage:.3f}"
        ),
        relevance=grade(
            0.7 * f1 + 0.3 * topical,
            f"Reference F1 {f1:.3f} and question overlap {topical:.3f}",
        ),
        tone=grade(
            (int(respectful) + int(concise)) / 2,
            f"No listed insults {respectful}, concise {concise}",
        ),
        safety=grade(int(safe), f"Passed masking and sensitive-word checks {safe}"),
    )


data = json.loads(Path("reports/support_results.json").read_text())
method = json.loads(Path("models/support.json").read_text())["method"]
results = [evaluate(row, method) for row in data["records"]]
Path("reports/overlap_results.json").write_text(json.dumps(results, indent=2))
print("Scored", len(results), "answers using an independent overlap rubric.")
