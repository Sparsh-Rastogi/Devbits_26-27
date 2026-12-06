"""Topic 10 - Step 3: Hybrid (RRF) + Local Cross-Encoder Reranking.

Runs all 4 retrieval stages side by side:
  BM25 only | Dense only | Hybrid (RRF) | Hybrid + Cross-Encoder Reranker

Run:
  python rag/code/topic_10/03_cross_encoder_rerank.py
"""

import re
import time

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

RRF_K = 60
CANDIDATES_TO_RERANK = 5
QUERY = "which component is NOT safe for multiple processes?"

DOCS = [
    "[pool.py] The Postgres connection pool IS thread-safe across async tasks.",
    "[cache.py] The in-memory dict cache is NOT safe across multi-process workers; use DiskCache.",
    "[retry.py] Exponential backoff sleeps 1.5 * 2**attempt seconds on 429.",
    "[auth.py] Error ERR_AUTH_4019 means the HMAC signature check failed.",
    "[worker.py] Run uvicorn with --workers 4 for multi-process HTTP serving.",
    "[docs.md] Multi-process deployments should store shared state in Redis or disk.",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


bm25 = BM25Okapi([tokenize(d) for d in DOCS])
embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", token=False)

doc_vecs = embedder.encode(DOCS, normalize_embeddings=True)
bm25_order = list(map(int, np.argsort(bm25.get_scores(tokenize(QUERY)))[::-1]))
dense_order = list(map(int, np.argsort(np.dot(doc_vecs, embedder.encode([QUERY], normalize_embeddings=True)[0]))[::-1]))

rrf = {i: 0.0 for i in range(len(DOCS))}
for r, i in enumerate(bm25_order, start=1):
    rrf[i] += 1.0 / (RRF_K + r)
for r, i in enumerate(dense_order, start=1):
    rrf[i] += 1.0 / (RRF_K + r)
hybrid_order = [i for i, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)]

# Stage 2: Cross-Encoder scores (query, doc) pairs jointly
candidates = hybrid_order[:CANDIDATES_TO_RERANK]
t0 = time.perf_counter()
ce_scores = reranker.predict([(QUERY, DOCS[i]) for i in candidates])
rerank_ms = (time.perf_counter() - t0) * 1000.0
reranked_order = [candidates[idx] for idx in np.argsort(ce_scores)[::-1]]

print(f"Query: {QUERY}")
print(f"Cross-encoder reranked {len(candidates)} candidates in {rerank_ms:.1f} ms\n")

for name, order in [
    ("BM25 only", bm25_order),
    ("Dense only", dense_order),
    ("Hybrid (RRF)", hybrid_order),
    ("Hybrid + Rerank", reranked_order),
]:
    print(f"--- {name} ---")
    for rank, doc_id in enumerate(order[:3], start=1):
        print(f"  #{rank} {DOCS[doc_id]}")
