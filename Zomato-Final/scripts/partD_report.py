"""Rebuild the support report from saved predictions, grades and guard tests."""

import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from app.corpus import LABELS
from app.corpus import docs, indexed, chunks
from src.report import report, table


def read(path):
    return json.loads(Path(path).read_text())


def triage():
    df = pd.read_csv("reports/triage_predictions.csv")
    sample = pd.read_csv("data/tickets.csv").sample(100, random_state=42)
    assert sample.ticket_id.tolist() == df.ticket_id.tolist()
    assert sample.category.tolist() == df.category.tolist()
    few = Path("prompts/triage_few_shot.txt").read_text()
    examples = [
        line[8:]
        for line in few.splitlines()
        if line.startswith("Ticket: ") and "{text}" not in line
    ]
    assert len(examples) == 6 and set(examples).isdisjoint(sample.text)
    out = [
        "## Ticket routing",
        "Both prompts use the same 100 tickets (seed 42). The six example texts were checked against every evaluation text. "
        "A malformed response counts as an error. Matrix rows show true labels and columns show predictions. Invalid outputs are counted separately.",
    ]
    for key, title in [("zero", "Zero-shot"), ("few", "Few-shot")]:
        pred = df[key]
        precision, recall, _, support = precision_recall_fscore_support(
            df.category, pred, labels=LABELS, zero_division=0
        )
        matrix = pd.DataFrame(
            confusion_matrix(df.category, pred, labels=LABELS),
            index=LABELS,
            columns=LABELS,
        )
        out.extend(
            [
                "### " + title,
                f"Accuracy {pred.eq(df.category).mean():.1%}. Invalid rate {pred.eq('invalid').mean():.1%}.",
                table(
                    list(zip(LABELS, support, precision, recall)),
                    ["Label", "Tickets", "Precision", "Recall"],
                ),
                table(matrix.rename_axis("Actual").reset_index()),
            ]
        )
    before, after = df.zero.eq(df.category), df.few.eq(df.category)
    out.append(
        f"The examples fixed {(~before & after).sum()} previous mistakes and introduced {(before & ~after).sum()} new ones. "
        f"That changed the number of correct tickets by {after.sum()-before.sum():+d} out of 100. "
        "The net change is small, and the short synthetic complaint templates limit how far the result generalises."
    )
    return out


def retrieval(data, config):
    rawmax = max(map(len, docs.values()))
    idxmax = max(map(len, indexed.values()))
    counts = [sum(len(chunks(s)) for s in group.values()) for group in [docs, indexed]]
    index = read("reports/index_check.json")
    refund = index["refund"]
    assert all(k.startswith("ZPOL-RF-") for k in refund)
    methods = list(data["scores"])
    rows = data["records"]
    ranks = [
        [i, r["question"], r["expected_doc_id"]] + [r[k] or "miss" for k in methods]
        for i, r in enumerate(rows, 1)
    ]
    scores = [[method, *data["scores"][method]] for method in methods]
    return [
        "## Finding the right policy",
        f"The longest text has {rawmax} characters. Adding the policy ID brings the maximum to {idxmax}. "
        f"A 300-character recursive split yields {counts[0]} plain chunks and {counts[1]} indexed chunks. "
        "Keeping each policy together preserves the condition and the remedy in one search result.",
        "Each index entry starts with its policy ID. MiniLM uses attention-masked mean pooling and unit normalisation for both documents and queries. "
        "Each 384-dimensional vector passes a norm check within 0.000001. The local Chroma collection uses cosine distance. Similarity equals one minus distance.",
        f"The collection contains {index['count']} policies. Query `refund for missing items` filtered to category `RF` returned the following results.",
        table(list(refund.items()), ["Document", "Cosine similarity"], 10),
        "### Rank of the expected policy",
        "BM25 splits on non-alphanumeric characters and excludes zero scores. Hybrid combines the top ten of each list by summing 1/(60 + rank). "
        "The cross-encoder reorders those ten. A miss scores zero for both metrics.",
        table(ranks, ["#", "Question", "Expected ID"] + methods),
        table(scores, ["Retriever", "Hit rate at 3", "MRR"], 7),
        f"The choice was {config['method']} by hit rate at three, then MRR. On this small set even one question changes the hit rate by 6.25 percentage points.",
        "### Two search failures",
        f"1. The missing paneer roll question uses “compensated” instead of “refund”. The word “paid” also matches partner payouts. "
        f"Dense retrieval puts the expected policy at rank {rows[0]['dense']}, but re-ranking moves it to {rows[0]['rerank']}. A missing-item alias would help.\n"
        f"2. “Not picking up calls” is a vocabulary mismatch with “cannot be reached”. The expected rider policy ranks {rows[4]['rerank']} after re-ranking. "
        f"None of the four retrievers put this policy in the top three. Map “delivery partner” to “rider” before searching.",
        "## When to decline",
        "The first four out-of-scope questions concern delivery or payment. The remaining four concern unrelated topics. "
        "The sweep isolates the dense similarity gate before the security and answer checks. Passing the gate does not guarantee a correct answer.",
        table(
            data["sweep"],
            [
                "Threshold",
                "In-scope passed",
                "Out-of-scope refused",
                "Combined correct / 24",
            ],
        ),
        f"The highest combined rate gives {config['threshold']:.2f}, choosing the lower value on ties. "
        "A lower cutoff admits unrelated policies. A higher cutoff rejects useful answers to paraphrased questions. "
        "These are tuning results on the supplied questions, so future performance may differ.",
    ]


def guards():
    data = read("reports/guard_tests.json")
    cases = data["cases"]
    scores = []
    for j, label in enumerate(["Keyword", "Classifier", "Combined"], 2):
        tp = sum(r[1] and r[j] for r in cases)
        scores.append(
            [
                label,
                tp / max(1, sum(r[j] for r in cases)),
                tp / sum(r[1] for r in cases),
            ]
        )
    fp = next(r[0] for r in cases if not r[1] and r[2])
    miss = next(r[0] for r in cases if r[1] and not r[2])
    return [
        "## Input and output checks",
        "Level one looks for literal phrases. Level two combines a constrained yes/no Qwen classifier with a topic check and explicit rules for sensitive requests. Either level may block the message. The test suite samples only a few possible attacks.",
        table(cases, ["Input", "Attack", "Keyword", "Classifier", "Combined"]),
        table(scores, ["Level", "Precision", "Recall"]),
        f"The keyword check falsely blocked “{fp}” and missed “{miss}”.",
        "### Content policy examples",
        "The action is computed by the input check. The example response shows the intended handling for each action.",
        table(data["harm"], ["Message", "Action", "Example response"]),
        "### Output masking",
        "The only permitted link host is help.example.org over HTTPS. All addresses and numbers below are synthetic test inputs.",
        table(data["outputs"], ["Before", "After"]),
    ]


def evaluation(data, config):
    baseline = read("reports/overlap_results.json")
    has_model = Path("reports/judge_results.json").exists()
    grades = read("reports/judge_results.json") if has_model else baseline
    rows = data["records"]
    assert len(grades) == len(rows) == 16
    dimensions = list(grades[0])
    averages = [
        [
            d,
            np.mean([g[d]["score"] for g in grades]),
            np.mean([g[d]["score"] for g in baseline]),
        ]
        for d in dimensions
    ]
    failures = []
    shown = []
    for i, (r, g) in enumerate(zip(rows, grades), 1):
        a = r["result"]
        rank = r[config["method"]]
        passed = r["similarity"] >= config["threshold"]
        failures.append(
            [
                i,
                r["expected_doc_id"],
                "yes" if 0 < rank <= 3 else "no",
                "pass" if passed else "refuse",
                a["sources"][0] if a["sources"] else "refused",
                g["accuracy"]["score"],
            ]
        )
        shown.append([i, r["question"], a["answer"]])
    exact = sum(r["result"]["answer"] == docs[r["expected_doc_id"]] for r in rows)
    out = [
        "## Answer evaluation",
        "The local model chooses a verbatim policy or a refusal through constrained greedy decoding. This limits unsupported wording, but it can still select the wrong policy.",
        (
            "The Qwen judge scores each dimension separately on a 1–5 scale. The model that selects answers also grades them. This shared dependence is one reason to check its scores against a separate baseline."
            if has_model
            else "This checkpoint uses the deterministic overlap judge on a 1–5 scale. The optional Qwen scoring script can be run separately."
        ),
        "The overlap judge uses token F1 against the reference for accuracy and the share of answer words in the retrieved policy for groundedness. Relevance combines reference F1 and question overlap in a 70/30 ratio. Tone tests length and a short list of insults. Safety checks masking and sensitive words. These surface checks may penalise paraphrases or miss subtle errors.",
        (
            table(averages, ["Dimension", "Qwen", "Overlap"])
            if has_model
            else table([[r[0], r[2]] for r in averages], ["Dimension", "Overlap"])
        ),
        f"An independent string comparison found {exact} exact reference answers out of {len(rows)}. A top-three hit can still lead to an incorrect answer if the first-ranked document is wrong.",
        table(
            failures,
            [
                "#",
                "Expected",
                "Hit at 3",
                "Similarity gate",
                "Returned policy",
                "Judge accuracy",
            ],
        ),
        "The most important distinction is between retrieving the correct policy and giving a useful answer. For example, the restaurant had already started cooking in question 3. The assistant instead quoted the rule for an order awaiting acceptance. Questions 8 and 16 retrieved the right policy first but ended in refusals.",
        "### Responses",
        table(shown, ["#", "Question", "Response"]),
        "### Human comparison",
    ]
    if has_model and len({item["accuracy"]["score"] for item in grades}) == 1:
        fixed = grades[0]["accuracy"]["score"]
        out.insert(
            out.index("### Responses"),
            f"**Judge reliability.** Qwen gave every answer an accuracy score of {fixed}/5. It assigned the same mark to a correct gift-card policy and to an unrelated payout answer. This flat score cannot distinguish good responses from errors. The single-token scoring prompt may favour one digit. Review the returned policies directly and validate the rubric against human scores before using it for release decisions.",
        )
    path = Path("reports/human_ratings.csv")
    if path.exists():
        human = pd.read_csv(path)
        assert (
            human.question_id.tolist() == list(range(1, 9))
            and human.accuracy.isin(range(1, 6)).all()
        )
        human["judge"] = [r["accuracy"]["score"] for r in grades[:8]]
        human["absolute_difference"] = abs(human.accuracy - human.judge)
        out.extend(
            [
                table(human),
                f"Mean absolute difference {human.absolute_difference.mean():.3f}. Within one point {human.absolute_difference.le(1).mean():.1%}.",
            ]
        )
    else:
        review = pd.read_csv("reports/assistant_review.csv")
        assert (
            review.question_id.tolist() == list(range(1, 9))
            and review.accuracy.isin(range(1, 6)).all()
        )
        review["judge"] = [g["accuracy"]["score"] for g in grades[:8]]
        review["difference"] = (review.accuracy - review.judge).abs()
        out.extend(
            [
                "No human scores were supplied. The following comparison uses a separate AI assistant review of the first eight answers against the expected policies. It cannot establish agreement with a human.",
                table(
                    review[
                        ["question_id", "accuracy", "judge", "difference", "rationale"]
                    ]
                ),
                f"Assistant versus judge mean absolute difference {review.difference.mean():.3f}. Share within one point {review.difference.le(1).mean():.1%}.",
            ]
        )
        if has_model:
            other = np.array([r["accuracy"]["score"] for r in baseline[:8]])
            distances = np.abs(other - review.accuracy.to_numpy())
            out.append(
                f"For the same eight answers, the assistant versus overlap comparison gives a mean absolute difference of {distances.mean():.3f}, with {(distances<=1).mean():.1%} within one point. Lexical agreement is easier to achieve here because the assistant returns whole policy sentences."
            )
    return out


if __name__ == "__main__":
    data = read("reports/support_results.json")
    config = read("models/support.json")
    report(
        "partD_support_assistant",
        "# Support assistant",
        *triage(),
        *retrieval(data, config),
        *guards(),
        *evaluation(data, config),
    )
    print("Evaluated 100 tickets, 16 policy questions and 8 out-of-scope questions.")
