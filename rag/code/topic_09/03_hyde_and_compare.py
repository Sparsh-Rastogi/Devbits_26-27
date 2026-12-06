"""Topic 9 - Step 3: HyDE vs. Raw vs. Rewrite vs. Multi-Query (Recall@2 Benchmark).

Implements HyDE (Hypothetical Document Embeddings) and compares all 4 retrieval
strategies on a 5-question inline benchmark.

Run:
  python rag/code/topic_09/03_hyde_and_compare.py
"""

import sys
from pathlib import Path

import numpy as np
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_total_usage

HYDE_MAX_TOKENS = 80
TOP_K = 2

DOCS = {
    "retry.py": "On HTTP 429 RateLimitError, retry_call pauses 1.5 * 2**attempt seconds with jitter.",
    "cache.py": "DiskCache hashes model + messages with SHA-256 and stores JSON under .cache/.",
    "chunker.py": "tree_sitter splits source files on AST function_definition nodes with start_line and end_line.",
    "loader.py": "FileLoader ignores .git, .venv, node_modules, lockfiles, and binaries over 100 KB.",
    "eval.py": "RAG Triad scores Context Relevance, Groundedness, and Answer Relevance on a 1-5 scale.",
    "auth.py": "verify_jwt() checks HS256 signature and rejects expired bearer tokens.",
}

BENCHMARK = [
    ("why does it pause longer after each 429 error?", "retry.py"),
    ("how do we skip re-paying tokens on identical runs?", "cache.py"),
    ("how do we avoid cutting python functions in half?", "chunker.py"),
    ("how do we keep node_modules out of the vector index?", "loader.py"),
    ("what metrics measure groundedness and relevance?", "eval.py"),
]


class QueryList(BaseModel):
    queries: list[str]


names = list(DOCS.keys())
texts = list(DOCS.values())
embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
doc_vecs = embedder.encode(texts, normalize_embeddings=True)
llm_calls = []


def top_k_files(query_texts: list[str], k: int = TOP_K) -> list[str]:
    best = {}
    for qt in query_texts:
        q_vec = embedder.encode([qt], normalize_embeddings=True)[0]
        scores = np.dot(doc_vecs, q_vec)
        for i in np.argsort(scores)[::-1][:k]:
            best[names[i]] = max(best.get(names[i], -1.0), float(scores[i]))
    return [f for f, _ in sorted(best.items(), key=lambda x: x[1], reverse=True)[:k]]


hits = {"raw": 0, "rewrite": 0, "multi_query": 0, "hyde": 0}

for question, gold_file in BENCHMARK:
    # 1. Raw
    if gold_file in top_k_files([question]):
        hits["raw"] += 1

    # 2. Rewrite
    r_rw = chat_completion(
        [{"role": "system", "content": "Rewrite as a concise 5-8 word code search query. Only output the query."},
         {"role": "user", "content": question}],
        model="fast", temperature=0.0,
    )
    llm_calls.append(r_rw)
    if gold_file in top_k_files([r_rw.content.strip()]):
        hits["rewrite"] += 1

    # 3. Multi-Query
    r_mq = chat_completion(
        [{"role": "system", "content": 'Return JSON {"queries": [q1, q2, q3]} with 3 short search queries.'},
         {"role": "user", "content": question}],
        model="fast", temperature=0.2, response_format={"type": "json_object"},
    )
    llm_calls.append(r_mq)
    mq = QueryList.model_validate_json(r_mq.content).queries[:3]
    if gold_file in top_k_files(mq):
        hits["multi_query"] += 1

    # 4. HyDE (generate a hypothetical code/doc sentence, then embed THAT)
    r_hyde = chat_completion(
        [{"role": "system", "content": "Write 1 short technical documentation sentence that directly answers the question."},
         {"role": "user", "content": question}],
        model="fast", temperature=0.0, max_tokens=HYDE_MAX_TOKENS,
    )
    llm_calls.append(r_hyde)
    if gold_file in top_k_files([r_hyde.content.strip()]):
        hits["hyde"] += 1

print(f"Recall@{TOP_K} across {len(BENCHMARK)} vague queries:")
for name, count in hits.items():
    print(f"  {name:<12}: {count}/{len(BENCHMARK)} ({count / len(BENCHMARK):.0%})")

print_total_usage(llm_calls)
