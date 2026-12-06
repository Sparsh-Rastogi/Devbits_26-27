"""Topic 12 - Step 1: Retrieval Metrics (Recall@k & MRR) From Scratch.

Compares Dense-only vs. Hybrid (BM25 + Dense via RRF) on a 6-question
golden set without making any LLM calls.

Run:
  python rag/code/topic_12/01_retrieval_metrics.py
"""

import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

TOP_K = 2  # Try 1, 2, 3

DOCS = [
    ("retry.py", "On HTTP 429 RateLimitError, retry_call sleeps 1.5 * 2**attempt seconds."),
    ("cache.py", "DiskCache hashes model + messages with SHA-256 and writes JSON to .cache/."),
    ("auth.py", "Error ERR_AUTH_4019 means the HS256 bearer signature failed verification."),
    ("chunker.py", "tree_sitter splits Python AST nodes while recording start_line and end_line."),
    ("loader.py", "FileLoader skips .git, .venv, node_modules, and lockfiles over 100 KB."),
    ("eval.py", "RAG Triad scores Context Relevance, Groundedness, and Answer Relevance 1-5."),
]

GOLDEN = [
    ("how does exponential backoff handle 429 errors?", "retry.py"),
    ("where are cached completions saved on disk?", "cache.py"),
    ("what causes ERR_AUTH_4019?", "auth.py"),
    ("how do we track line numbers when chunking code?", "chunker.py"),
    ("which folders are ignored during ingestion?", "loader.py"),
    ("what are the three RAG Triad dimensions?", "eval.py"),
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


names = [n for n, _ in DOCS]
texts = [t for _, t in DOCS]
embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
doc_vecs = embedder.encode(texts, normalize_embeddings=True)
bm25 = BM25Okapi([tokenize(t) for t in texts])


def score_config(mode: str) -> tuple[float, float]:
    recalls, mrrs = [], []
    for q, gold in GOLDEN:
        dense_order = list(map(int, np.argsort(np.dot(doc_vecs, embedder.encode([q], normalize_embeddings=True)[0]))[::-1]))
        if mode == "dense":
            ranked = [names[i] for i in dense_order]
        else:
            bm25_order = list(map(int, np.argsort(bm25.get_scores(tokenize(q)))[::-1]))
            rrf = {i: 0.0 for i in range(len(DOCS))}
            for r, i in enumerate(bm25_order, start=1):
                rrf[i] += 1.0 / (60 + r)
            for r, i in enumerate(dense_order, start=1):
                rrf[i] += 1.0 / (60 + r)
            ranked = [names[i] for i, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)]

        top = ranked[:TOP_K]
        recalls.append(1.0 if gold in top else 0.0)
        mrrs.append(1.0 / (top.index(gold) + 1) if gold in top else 0.0)
    return sum(recalls) / len(recalls), sum(mrrs) / len(mrrs)


for mode in ["dense", "hybrid"]:
    rec, mrr = score_config(mode)
    print(f"{mode:<8} | Recall@{TOP_K} = {rec:.2f} | MRR@{TOP_K} = {mrr:.2f}")
