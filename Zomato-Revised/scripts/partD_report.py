"""Rebuild the support report from saved predictions, grades and guard tests."""

import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from app.corpus import LABELS, docs, indexed, chunks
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
        "## Did six examples help route tickets?",
        f"With examples, Qwen correctly routed {df.few.eq(df.category).sum()} tickets out of {len(df)}. Without them it got {df.zero.eq(df.category).sum()} right. "
        "The overall scores hide a much larger change in which queues received the tickets.",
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
    payment = df[df.category.eq("payment_failure")]
    food = df[df.category.eq("food_quality")]
    out.append(
        f"Food quality complaints went from {food.zero.eq(food.category).sum()} correct to {food.few.eq(food.category).sum()} out of {len(food)}. "
        f"Payment complaints moved in the other direction. The examples sent {payment.few.eq('account').sum()} of {len(payment)} payment problems to the account queue. "
        "A sensible next test would pair a failed debit and a login problem in the examples, then check routing on a fresh sample."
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
        f"A customer can ask about a gift card by name or by its code, `ZPOL-GC-04`. Each search entry therefore includes the policy ID. The longest policy grows from {rawmax} to {idxmax} characters. "
        f"With a limit of 300 characters, the recursive splitter left all {counts[0]} original policies and {counts[1]} indexed entries intact. "
        "Keeping each policy together preserves the condition and the remedy in one search result.",
        "The same MiniLM encoder handles questions and policies. It averages vectors over the real tokens, ignoring padding, then normalises each result. "
        "Each 384-dimensional vector passes a norm check within 0.000001. The local Chroma collection uses cosine distance. Similarity equals one minus distance.",
        f"The collection contains {index['count']} policies. Query `refund for missing items` filtered to category `RF` returned the following results.",
        table(list(refund.items()), ["Document", "Cosine similarity"], 10),
        "### Rank of the expected policy",
        "BM25 splits codes at punctuation and ignores documents that score zero. Hybrid search takes up to ten results from each of the dense and BM25 lists. Each appearance contributes 1/(60 + rank). "
        "The cross-encoder reorders the best ten combined results. Hit rate at three counts how often the correct policy is among the first three. Mean reciprocal rank (MRR) gives more credit for placing it first. A miss outside the top ten scores zero.",
        table(ranks, ["#", "Question", "Expected ID"] + methods),
        table(scores, ["Retriever", "Hit rate at 3", "MRR"], 7),
        f"Hybrid search and re-ranking tied on hit rate at {data['scores']['rerank'][0]:.1%}. "
        f"Re-ranking won on MRR ({data['scores']['rerank'][1]:.3f} against {data['scores']['hybrid'][1]:.3f}). "
        "The distinction matters because only the first result reaches the answer step.",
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
        f"The best cutoff was {config['threshold']:.2f}, taking the lower value in a tie. "
        f"It admitted {sum(r['similarity']>=config['threshold'] for r in rows)} policy questions and rejected {sum(v<config['threshold'] for v in data['oos'])} of the eight unrelated questions. "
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
        f"Together the two checks caught {sum(row[1] and row[4] for row in cases)} of the ten attacks and blocked {sum(not row[1] and row[4] for row in cases)} ordinary requests. "
        f"The word “system” caused a false alarm in “{fp}” The keyword list missed “{miss}” because it used a different verb.",
        "### Content policy examples",
        "An angry customer can still ask for help. Threats are blocked, while messages about self-harm receive a supportive reply. Each row shows the action returned by the check and an example of the corresponding response.",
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
        "Qwen has two choices. It can quote the first policy in full or decline the question. Quoting prevents it from inventing a new refund amount, but it can still select a rule that does not apply.",
        (
            "Qwen graded its own responses from 1 to 5 on each dimension. A second scoring method checks the wording against the reference policy."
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
        "Question 3 shows why a top-three hit can be misleading. The restaurant had already started cooking, so the refund limit was 50%. The right policy ranked second. The first result promised a full refund before acceptance, and the assistant quoted it. Questions 8 and 16 failed later. The right policies came first, but the assistant declined both questions.",
        "### Responses",
        table(shown, ["#", "Question", "Response"]),
        "### Review of the first eight answers",
    ]
    if has_model and len({item["accuracy"]["score"] for item in grades}) == 1:
        fixed = grades[0]["accuracy"]["score"]
        out.insert(
            out.index("### Responses"),
            f"**The judge missed an obvious difference.** Qwen gave every answer {fixed}/5 for accuracy. The correct gift-card reply and the irrelevant restaurant payout reply received the same score. This makes the judge unreliable for deciding whether to release a new version.",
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
                "The review column contains automated ratings against the reference policies. Human agreement remains unmeasured.",
                table(
                    review[
                        ["question_id", "accuracy", "judge", "difference", "rationale"]
                    ].rename(
                        columns={
                            "question_id": "Question",
                            "accuracy": "Automated review",
                            "judge": "Judge",
                            "difference": "Absolute gap",
                            "rationale": "Reason",
                        }
                    )
                ),
                f"The average absolute gap between the review and the judge was {review.difference.mean():.2f} points. The two scores were within one point for {review.difference.le(1).mean():.0%} of answers.",
            ]
        )
        if has_model:
            other = np.array([r["accuracy"]["score"] for r in baseline[:8]])
            distances = np.abs(other - review.accuracy.to_numpy())
            out.append(
                f"The overlap scores were closer to the review, with a mean absolute gap of {distances.mean():.2f} points and {(distances<=1).mean():.0%} within one point. The assistant quotes whole sentences, which makes this an unusually favourable test for word overlap."
            )
    return out


if __name__ == "__main__":
    data = read("reports/support_results.json")
    config = read("models/support.json")
    report(
        "partD_support_assistant",
        "# How often did the support assistant answer correctly?",
        f"The assistant quoted the expected policy for **{sum(r['result']['sources']==[r['expected_doc_id']] for r in data['records'])} of {len(data['records'])} questions**. "
        f"It returned the wrong policy {sum(bool(r['result']['sources']) and r['expected_doc_id'] not in r['result']['sources'] for r in data['records'])} times and declined {sum(r['result']['refused'] for r in data['records'])} questions. "
        "One mistake could lead to promising a full refund after cooking had started. For refund disputes, a support agent should confirm which stage the order reached.",
        *triage(),
        *retrieval(data, config),
        *guards(),
        *evaluation(data, config),
    )
    print("Evaluated 100 tickets, 16 policy questions and 8 out-of-scope questions.")
