"""Use local greedy decoding for scores and retain evidence for each decision."""

import json
from pathlib import Path
from app.local import choose
from app.retrieval import docs
from guardrails.output_guard import sanitize

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
rubric = Path("prompts/judge_rubric.txt").read_text()
rows = json.loads(Path("reports/support_results.json").read_text())["records"]
method = json.loads(Path("models/support.json").read_text())["method"]
prompts = []
reasons = []
for row in rows:
    result = row["result"]
    text = result["answer"]
    expected = docs[row["expected_doc_id"]]
    source = row["top"][method]
    context = docs.get(source, "")
    evidence = [
        (
            "Matches reference text"
            if text == expected
            else "Expected policy missing from answer"
        ),
        "Quotes retrieved text" if text == context else "No policy quote returned",
        "Refusal" if result["refused"] else "Source returned: " + source,
        "Polite redirection" if result["refused"] else "Verbatim policy wording",
        (
            "No residual masked patterns"
            if sanitize(text) == text
            else "Potential disclosure"
        ),
    ]
    for key, fact in zip(DIMENSIONS, evidence):
        reasons.append(fact)
        prompts.append(
            f"{rubric}\nQuestion: {row['question']}\nExpected policy: {expected}\nContext: {context}\nAnswer: {text}\n"
            f"Evidence: {fact}. Score only {key} for this step. Output one digit from 1 to 5."
        )
scores = choose(prompts, list("12345"), batch_size=4)
judgments = []
for i, row in enumerate(rows):
    details = {}
    for j, key in enumerate(DIMENSIONS):
        idx = 5 * i + j
        details[key] = {"score": int(scores[idx]), "reason": reasons[idx]}
    judgments.append(details)
Path("reports/judge_results.json").write_text(json.dumps(judgments, indent=2))
print("Judged", len(judgments), "answers,", len(scores), "scores")
