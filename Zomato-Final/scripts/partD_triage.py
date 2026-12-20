from pathlib import Path
import json
import pandas as pd
from app.triage import batch_classify, LABELS

tickets = pd.read_csv("data/tickets.csv")
evaluation = tickets.sample(100, random_state=42)
unused = tickets[~tickets.text.isin(evaluation.text)]
zero = Path("prompts/triage_zero_shot.txt").read_text()
examples = [unused.loc[unused.category.eq(c), "text"].iloc[0] for c in LABELS]
assert set(examples).isdisjoint(evaluation.text)
pairs = "\n".join(
    "Ticket: " + t + "\n" + json.dumps({"category": c})
    for t, c in zip(examples, LABELS)
)
few = zero.replace("Ticket: {text}", pairs + "\nTicket: {text}")
Path("prompts/triage_few_shot.txt").write_text(few)
results = evaluation[["ticket_id", "category"]].copy()
for key, prompt in [("zero", zero), ("few", few)]:
    results[key] = batch_classify(evaluation.text.tolist(), prompt)
    print(
        key,
        "accuracy",
        results[key].eq(results.category).mean(),
        "invalid",
        results[key].eq("invalid").sum(),
        flush=True,
    )
results.to_csv("reports/triage_predictions.csv", index=False)
