import json
from app.local import generate

from app.corpus import LABELS


def parse(text):
    try:
        obj = json.loads(text)
        if (
            isinstance(obj, dict)
            and set(obj) == {"category"}
            and obj["category"] in LABELS
        ):
            return obj["category"]
    except ValueError:
        pass
    return "invalid"


def classify_ticket(text, prompt):
    return parse(generate([prompt.replace("{text}", text)], 24)[0])


def batch_classify(texts, prompt):
    return [
        parse(s) for s in generate([prompt.replace("{text}", t) for t in texts], 24)
    ]
