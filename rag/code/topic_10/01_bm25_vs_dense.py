"""Topic 10 - Step 1: BM25 vs. Dense Embeddings Side by Side.

Shows where BM25 wins (exact error codes / function names) and where
Dense embeddings win (paraphrases / concepts).

Run:
  python rag/code/topic_10/01_bm25_vs_dense.py
"""

import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DOCS = [
    "[auth.py] Error ERR_AUTH_4019 triggers when the HMAC signature fails verification.",
    "[auth.py] Error ERR_AUTH_4020 triggers when the refresh token has already been rotated.",
    "[ratelimit.py] TokenBucket throttles bursty clients to 30 requests per minute.",
    "[cache.py] DiskCache stores previous completions so identical prompts cost zero tokens.",
    "[worker.py] The in-memory cache is NOT safe for multi-process workers.",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


bm25 = BM25Okapi([tokenize(d) for d in DOCS])
embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
doc_vecs = embedder.encode(DOCS, normalize_embeddings=True)

QUERIES = [
    ("Exact error code", "ERR_AUTH_4019"),
    ("Conceptual paraphrase", "how do we stop abusive bursty traffic?"),
]

for label, q in QUERIES:
    bm25_scores = bm25.get_scores(tokenize(q))
    dense_scores = np.dot(doc_vecs, embedder.encode([q], normalize_embeddings=True)[0])

    top_bm25 = np.argsort(bm25_scores)[::-1][:2]
    top_dense = np.argsort(dense_scores)[::-1][:2]

    print(f"\n=== {label}: '{q}' ===")
    print("  BM25 top-2:")
    for i in top_bm25:
        print(f"    [{bm25_scores[i]:.2f}] {DOCS[i]}")
    print("  Dense top-2:")
    for i in top_dense:
        print(f"    [{dense_scores[i]:.3f}] {DOCS[i]}")
