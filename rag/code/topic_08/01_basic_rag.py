"""Topic 8 - Step 1: Minimal End-to-End Naive RAG Pipeline (~45 lines).

Embeds 5 small doc chunks -> retrieves top-k -> injects into prompt -> answers.

Run:
  python rag/code/topic_08/01_basic_rag.py
"""

import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_usage

TOP_K = 2
QUESTION = "How does the retry logic handle rate-limit errors?"

CHUNKS = [
    "[auth.py:1-10] verify_jwt() checks HMAC-SHA256 signature and token expiry.",
    "[cache.py:1-12] DiskCache stores JSON responses keyed by SHA-256 of model+messages.",
    "[retry.py:1-15] On HTTP 429 RateLimitError, retry_call waits 1.5 * 2**attempt seconds.",
    "[db.py:1-10] PostgresPool creates 5 connections at startup using psycopg3.",
    "[config.py:1-8] Default fast model is read from GROQ_MODEL_FAST in .env.",
]

# Step 1: Embed chunks + question
embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
chunk_vecs = embedder.encode(CHUNKS, normalize_embeddings=True)
q_vec = embedder.encode([QUESTION], normalize_embeddings=True)[0]

# Step 2: Retrieve top-k most similar chunks
scores = np.dot(chunk_vecs, q_vec)
top_ids = np.argsort(scores)[::-1][:TOP_K]
retrieved = [CHUNKS[i] for i in top_ids]

print("Retrieved chunks:")
for c in retrieved:
    print(" ", c)

# Step 3: Augment prompt and generate answer
context = "\n".join(retrieved)
res = chat_completion(
    [
        {"role": "system", "content": "Answer concisely using ONLY the retrieved context."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {QUESTION}"},
    ],
    model="fast",
    temperature=0.0,
)

print("\nAnswer:\n" + res.content.strip())
print_usage(res)
