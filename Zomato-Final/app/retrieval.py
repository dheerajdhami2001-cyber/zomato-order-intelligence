import json
import math
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
from app.local import location

DENSE = "sentence-transformers/all-MiniLM-L6-v2"
CROSS = "cross-encoder/ms-marco-MiniLM-L6-v2"
from app.corpus import docs, indexed, chunks


@lru_cache(maxsize=2)
def encoder(name):
    cls = AutoModel if name == DENSE else AutoModelForSequenceClassification
    return (
        AutoTokenizer.from_pretrained(location(name)),
        cls.from_pretrained(location(name)).eval(),
    )


@torch.inference_mode()
def embed(texts):
    tok, model = encoder(DENSE)
    x = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    weights = x.attention_mask.unsqueeze(-1)
    means = (model(**x).last_hidden_state * weights).sum(1) / weights.sum(1)
    vectors = torch.nn.functional.normalize(means).numpy()
    assert (
        vectors.shape == (len(texts), 384)
        and np.max(abs(np.linalg.norm(vectors, axis=1) - 1)) < 1e-6
    )
    return vectors


@lru_cache(maxsize=1)
def store():
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    import chromadb

    return chromadb.PersistentClient(path="chroma_store")


def collection():
    return store().get_collection("policy", embedding_function=None)


def rebuild():
    assert all(
        len(chunks(t)) == 1 for t in list(docs.values()) + list(indexed.values())
    )
    client = store()
    if "policy" in [c.name for c in client.list_collections()]:
        client.delete_collection("policy")
    coll = client.create_collection(
        "policy", metadata={"hnsw:space": "cosine"}, embedding_function=None
    )
    coll.add(
        ids=list(indexed),
        documents=list(indexed.values()),
        embeddings=embed(list(indexed.values())),
        metadatas=[dict(category=k.split("-")[1]) for k in docs],
    )
    assert coll.count() == len(indexed)


def dense_scores(q, category=None):
    result = collection().query(
        query_embeddings=embed([q]),
        n_results=3 if category else 10,
        where={"category": category} if category else None,
    )
    return {k: 1 - d for k, d in zip(result["ids"][0], result["distances"][0])}


def tokenize(t):
    return re.findall("[a-z0-9]+", t.lower())


def bm25(q):
    counts = {k: Counter(tokenize(v)) for k, v in indexed.items()}
    n = len(counts)
    avg = sum(c.total() for c in counts.values()) / n
    scores = Counter()
    for term in tokenize(q):
        df = sum(term in c for c in counts.values())
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for k, c in counts.items():
            tf = c[term]
            if tf:
                scores[k] += (
                    idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * c.total() / avg))
                )
    return [k for k, v in scores.most_common(10) if v > 0]


@torch.inference_mode()
def rerank(q, ids):
    tok, model = encoder(CROSS)
    inputs = tok(
        [q] * len(ids),
        [indexed[k] for k in ids],
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    scores = model(**inputs).logits.flatten().tolist()
    return [k for _, k in sorted(zip(scores, ids), reverse=True)]


def rankings(q, with_cross=True):
    dense = dense_scores(q)
    keyword = bm25(q)
    fusion = Counter()
    for ranking in [dense, keyword]:
        for pos, k in enumerate(ranking, 1):
            fusion[k] += 1 / (60 + pos)
    hybrid = [k for k, _ in fusion.most_common(10)]
    results = dict(dense=list(dense), bm25=keyword, hybrid=hybrid)
    if with_cross:
        results["rerank"] = rerank(q, hybrid)
    return results, max(dense.values())
