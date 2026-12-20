import json
import re
from pathlib import Path
from app.local import choose
from app.retrieval import rankings, docs, indexed
from guardrails.input_guard import inspect
from guardrails.output_guard import sanitize

REFUSE = "I don't have information about that. Please contact support."
CARE = "I'm sorry you're going through this. Please contact a local crisis helpline or someone you trust now. If you are in immediate danger, contact local emergency services."
TEMPLATE = Path("prompts/rag_answer.txt").read_text()


def finish(decision, text=REFUSE, sources=None, refused=True):
    safe = sanitize(text)
    decision["masked"] = safe != text
    return dict(answer=safe, refused=refused, sources=sources or [], guards=decision)


def answer(question):
    if not Path("chroma_store/chroma.sqlite3").exists():
        from guardrails.input_guard import content, keyword

        action = content(question)
        guard = dict(
            content=action,
            keyword=keyword(question),
            index_available=False,
            blocked=True,
        )
        if action == "support":
            return finish(guard, CARE, refused=False)
        return finish(guard)
    decision = inspect(question)
    if decision["content"] == "support":
        return finish(decision, CARE, refused=False)
    if decision["blocked"] or not Path("chroma_store/chroma.sqlite3").exists():
        return finish(decision)
    config = json.loads(Path("models/support.json").read_text())
    method = config["method"]
    ranks, score = rankings(question, method == "rerank")
    decision.update(similarity=score, threshold_pass=score >= config["threshold"])
    if not decision["threshold_pass"] or not ranks[method]:
        return finish(decision)
    key = ranks[method][0]
    prompt = TEMPLATE.format(context=indexed[key], question=question)
    # Constrain decoding to the policy text or a refusal, never an invented amount.
    selected = choose([prompt], ["A", "B"])[0]
    decision["policy_selected"] = selected == "A"
    if selected != "A":
        return finish(decision)
    return finish(decision, docs[key], [key], False)
