"""Embedding Service (shared by both paths): /embed and /rerank.

PoC stand-in: a hashed TF-IDF vector and a lexical reranker, so the slice runs with no model
download. The contract is what matters: both calls return the pinned model+version, and the
query path refuses a collection built with a different one.
"""
import hashlib
import math
from collections import Counter
from . import config
from .text import tokens


def _bucket(tok):
    return int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % config.EMBED_DIM


def embed(text, idf):
    """Returns {"model": ..., "vector": sparse dict bucket->weight, L2-normalised}."""
    tf = Counter(tokens(text))
    vec = {}
    for tok, n in tf.items():
        b = _bucket(tok)
        vec[b] = vec.get(b, 0.0) + (1 + math.log(n)) * idf.get(tok, idf.get("__default__", 1.0))
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {"model": config.EMBED_MODEL, "vector": {b: v / norm for b, v in vec.items()}}


def cosine(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def rerank(query, candidates, idf):
    """Stand-in for the cross-encoder: idf-weighted share of query terms found in the chunk."""
    q = set(tokens(query))
    total = sum(idf.get(t, idf.get("__default__", 1.0)) for t in q) or 1.0
    scored = []
    for c in candidates:
        ct = set(tokens(c["section_path"] + " " + c["text"]))
        hit = sum(idf.get(t, idf.get("__default__", 1.0)) for t in q & ct)
        heading = set(tokens(c["section_path"].split(">")[-1]))
        boost = len(q & heading) / max(1, len(heading))            # the section heading names the topic
        scored.append((round(0.8 * hit / total + 0.2 * boost, 3), c))
    scored.sort(key=lambda x: -x[0])
    return {"model": config.EMBED_MODEL, "results": scored}
