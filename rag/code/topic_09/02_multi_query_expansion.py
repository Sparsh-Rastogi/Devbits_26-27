"""Topic 9 - Step 2: Multi-Query Expansion.

Generates N alternative search queries from one broad user question,
retrieves for each query, and merges the unique chunks.

Run:
  python rag/code/topic_09/02_multi_query_expansion.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_usage

NUM_QUERIES = 3
BROAD_QUESTION = "How do we avoid hitting free-tier API limits and handle slowdowns?"

CHUNKS = [
    "[retry.py] Exponential backoff sleeps 1.5 * 2**attempt seconds on RateLimitError (429).",
    "[cache.py] DiskCache saves responses in .cache/ so repeated runs cost zero tokens.",
    "[models.py] Use GROQ_MODEL_FAST for judging/routing and GROQ_MODEL_SMART only for final answers.",
    "[chunker.py] tree-sitter splits Python files cleanly on function and class boundaries.",
    "[auth.py] verify_jwt() validates HS256 bearer tokens.",
]


class QueryList(BaseModel):
    queries: list[str]


embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
doc_vecs = embedder.encode(CHUNKS, normalize_embeddings=True)

res = chat_completion(
    [
        {
            "role": "system",
            "content": (
                f"Generate {NUM_QUERIES} distinct search queries to retrieve docs answering the question. "
                'Return ONLY JSON: {"queries": ["...", "..."]}'
            ),
        },
        {"role": "user", "content": BROAD_QUESTION},
    ],
    model="fast",
    temperature=0.3,
    response_format={"type": "json_object"},
)
queries = QueryList.model_validate_json(res.content).queries[:NUM_QUERIES]

print(f"Original: {BROAD_QUESTION}")
print("Expanded queries:")
seen = {}
for q in queries:
    print(" -", q)
    q_vec = embedder.encode([q], normalize_embeddings=True)[0]
    scores = np.dot(doc_vecs, q_vec)
    best_idx = int(np.argmax(scores))
    chunk = CHUNKS[best_idx]
    seen[chunk] = max(seen.get(chunk, 0.0), float(scores[best_idx]))

print(f"\nMerged unique hits ({len(seen)} chunks):")
for chunk, score in sorted(seen.items(), key=lambda x: x[1], reverse=True):
    print(f"  [{score:.3f}] {chunk}")
print_usage(res, "multi-query")
