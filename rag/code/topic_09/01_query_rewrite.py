"""Topic 9 - Step 1: Query Rewriting Before Retrieval.

Rewrites a vague conversational question into a focused search query,
then compares top-2 retrieved chunks before vs. after rewriting.

Run:
  python rag/code/topic_09/01_query_rewrite.py
"""

import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_usage

VAGUE_QUERY = "why does my script wait longer and longer when the api tells it to slow down?"

CHUNKS = [
    "[auth.py] verify_jwt() checks HMAC signature and expiration timestamp.",
    "[retry.py] On HTTP 429 RateLimitError, exponential_backoff() sleeps 1.5 * 2**attempt seconds.",
    "[cache.py] DiskCache hashes model + messages with SHA-256 and writes JSON to .cache/.",
    "[loader.py] skip_junk() ignores .git, .venv, node_modules, and lockfiles.",
    "[billing.py] Monthly invoices are emailed to org admins on the 1st of each month.",
]

embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
doc_vecs = embedder.encode(CHUNKS, normalize_embeddings=True)


def search(query: str, k: int = 2) -> list[tuple[float, str]]:
    q_vec = embedder.encode([query], normalize_embeddings=True)[0]
    scores = np.dot(doc_vecs, q_vec)
    top_ids = np.argsort(scores)[::-1][:k]
    return [(float(scores[i]), CHUNKS[i]) for i in top_ids]


print(f"Raw query: {VAGUE_QUERY}")
for score, text in search(VAGUE_QUERY):
    print(f"  [{score:.3f}] {text}")

res = chat_completion(
    [
        {"role": "system", "content": "Rewrite the user question into a concise 4-8 word technical search query. Output ONLY the query."},
        {"role": "user", "content": VAGUE_QUERY},
    ],
    model="fast",
    temperature=0.0,
)
rewritten = res.content.strip().strip('"')

print(f"\nRewritten query: {rewritten}")
for score, text in search(rewritten):
    print(f"  [{score:.3f}] {text}")
print_usage(res, "rewrite")
