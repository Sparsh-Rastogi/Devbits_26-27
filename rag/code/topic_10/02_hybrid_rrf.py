"""Topic 10 - Step 2: Hybrid Search With Reciprocal Rank Fusion (RRF).

Combines BM25 and Dense rankings without worrying about incompatible score scales:
  RRF_score(doc) = 1 / (RRF_K + rank_bm25) + 1 / (RRF_K + rank_dense)

Run:
  python rag/code/topic_10/02_hybrid_rrf.py
"""

import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

RRF_K = 60
QUERY = "why did ERR_AUTH_4019 stop my login request?"

DOCS = [
    "[auth.py] Error ERR_AUTH_4019 triggers when the HMAC signature fails verification.",
    "[auth.py] Error ERR_AUTH_4020 triggers when the refresh token has already been rotated.",
    "[login.py] Login endpoint validates email, password hash, and MFA challenge.",
    "[ratelimit.py] TokenBucket throttles clients to 30 requests per minute.",
    "[worker.py] The in-memory cache is NOT safe for multi-process workers.",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


bm25 = BM25Okapi([tokenize(d) for d in DOCS])
embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
doc_vecs = embedder.encode(DOCS, normalize_embeddings=True)

bm25_rank = np.argsort(bm25.get_scores(tokenize(QUERY)))[::-1]
dense_rank = np.argsort(np.dot(doc_vecs, embedder.encode([QUERY], normalize_embeddings=True)[0]))[::-1]

rrf_scores = {i: 0.0 for i in range(len(DOCS))}
for rank, doc_id in enumerate(bm25_rank, start=1):
    rrf_scores[int(doc_id)] += 1.0 / (RRF_K + rank)
for rank, doc_id in enumerate(dense_rank, start=1):
    rrf_scores[int(doc_id)] += 1.0 / (RRF_K + rank)

hybrid_rank = [doc_id for doc_id, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)]

print(f"Query: {QUERY}\n")
print("BM25  #1:", DOCS[int(bm25_rank[0])])
print("Dense #1:", DOCS[int(dense_rank[0])])
print("\nHybrid (RRF) top-3:")
for rank, doc_id in enumerate(hybrid_rank[:3], start=1):
    print(f"  #{rank} (rrf={rrf_scores[doc_id]:.4f}) {DOCS[doc_id]}")
