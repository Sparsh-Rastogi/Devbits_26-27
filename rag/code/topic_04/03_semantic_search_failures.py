"""Topic 4 - Step 3: Semantic Search Strengths & Blind Spots.

Ranks a tiny corpus of docs/code against 3 types of queries:
  1. Paraphrase / conceptual query (embeddings win!)
  2. Negated condition (embeddings often confuse positive & negative!)
  3. Exact function/error identifier (embeddings struggle compared to keyword search!)

Run:
  python rag/code/topic_04/03_semantic_search_failures.py
"""

import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2", token=False)

CORPUS = [
    "def get_user_by_id(user_id): return db.query('SELECT * FROM users WHERE id=?', user_id)",
    "def list_active_sessions(org_id): return redis.smembers(f'sessions:{org_id}')",
    "The connection pool IS thread-safe when shared across FastAPI workers.",
    "The in-memory rate limiter is NOT thread-safe under multi-process workers.",
    "Error ERR_TOKEN_904 means the JWT signature expired more than 5 minutes ago.",
]

QUERIES = [
    "fetch a single user record from the database",
    "which component is NOT thread-safe?",
    "ERR_TOKEN_904",
]

doc_vecs = model.encode(CORPUS, normalize_embeddings=True)

for query in QUERIES:
    q_vec = model.encode([query], normalize_embeddings=True)[0]
    scores = np.dot(doc_vecs, q_vec)
    ranked_indices = np.argsort(scores)[::-1]

    print(f"\nQuery: {query}")
    for rank, idx in enumerate(ranked_indices[:3], start=1):
        print(f"  #{rank} (score={scores[idx]:.3f}) {CORPUS[idx]}")
