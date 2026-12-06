"""Topic 12 - Step 3: Config-Driven RAG Evaluation Runner (YAML).

Compares 3 pipeline configs over an inline golden question set:
  1. no_retrieval (baseline)
  2. naive_dense
  3. hybrid_rrf

Reports Recall@k, MRR, average Triad scores, tokens, and latency.
Supports `--max_questions` and `--sleep` for free-tier rate limits.

Run:
  python rag/code/topic_12/03_eval_runner.py
  python rag/code/topic_12/03_eval_runner.py --max_questions 3 --sleep 0.5
"""

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_total_usage

DEFAULT_CONFIG_YAML = """
top_k: 2
pipelines:
  - no_retrieval
  - naive_dense
  - hybrid_rrf
"""

DOCS = [
    ("retry.py", "On HTTP 429 RateLimitError, retry_call sleeps 1.5 * 2**attempt seconds up to 4 retries."),
    ("cache.py", "DiskCache hashes model + messages with SHA-256 and saves JSON inside .cache/."),
    ("auth.py", "Error ERR_AUTH_4019 means the HS256 bearer signature failed verification."),
    ("loader.py", "FileLoader skips .git, .venv, node_modules, and files larger than 100 KB."),
]

GOLDEN = [
    ("What happens when retry_call hits HTTP 429?", "retry.py"),
    ("What does error ERR_AUTH_4019 mean?", "auth.py"),
    ("Where does DiskCache store cached completions?", "cache.py"),
    ("Which directories does FileLoader ignore?", "loader.py"),
]


class Triad(BaseModel):
    context_relevance: int = Field(ge=1, le=5)
    groundedness: int = Field(ge=1, le=5)
    answer_relevance: int = Field(ge=1, le=5)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


parser = argparse.ArgumentParser(description="Run YAML-configured RAG evaluation.")
parser.add_argument("--config", default=None, help="Optional path to a YAML config file.")
parser.add_argument("--max_questions", type=int, default=len(GOLDEN), help="Limit questions to save quota.")
parser.add_argument("--sleep", type=float, default=0.0, help="Seconds to sleep between API calls.")
args = parser.parse_args()

cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8") if args.config else DEFAULT_CONFIG_YAML)
top_k = cfg["top_k"]
questions = GOLDEN[: args.max_questions]

names = [n for n, _ in DOCS]
texts = [t for _, t in DOCS]
embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
doc_vecs = embedder.encode(texts, normalize_embeddings=True)
bm25 = BM25Okapi([tokenize(t) for t in texts])

all_llm_calls = []
print(f"Evaluating {len(cfg['pipelines'])} pipelines on {len(questions)} question(s) (k={top_k})...\n")
print(f"{'Pipeline':<14} | {'Rec@k':>5} | {'MRR':>5} | {'CtxRel':>6} | {'Ground':>6} | {'AnsRel':>6} | {'Tokens':>6}")
print("-" * 68)

for pipe in cfg["pipelines"]:
    recs, mrrs, ctx_s, grd_s, ans_s, tok_sum = [], [], [], [], [], 0

    for q, gold_file in questions:
        # Step 1: Retrieve
        if pipe == "no_retrieval":
            retrieved_indices = []
        else:
            dense_ord = list(map(int, np.argsort(np.dot(doc_vecs, embedder.encode([q], normalize_embeddings=True)[0]))[::-1]))
            if pipe == "naive_dense":
                retrieved_indices = dense_ord[:top_k]
            else:
                bm25_ord = list(map(int, np.argsort(bm25.get_scores(tokenize(q)))[::-1]))
                rrf = {i: 0.0 for i in range(len(DOCS))}
                for r, i in enumerate(bm25_ord, start=1):
                    rrf[i] += 1.0 / (60 + r)
                for r, i in enumerate(dense_ord, start=1):
                    rrf[i] += 1.0 / (60 + r)
                retrieved_indices = [i for i, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)][:top_k]

        ret_files = [names[i] for i in retrieved_indices]
        recs.append(1.0 if gold_file in ret_files else 0.0)
        mrrs.append(1.0 / (ret_files.index(gold_file) + 1) if gold_file in ret_files else 0.0)

        context = "\n".join(f"[{names[i]}] {texts[i]}" for i in retrieved_indices) or "(no context provided)"

        # Step 2: Generate answer
        gen = chat_completion(
            [
                {"role": "system", "content": "Answer concisely using ONLY the context. If missing, say 'I don't know.'"},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"},
            ],
            model="fast",
            temperature=0.0,
        )
        all_llm_calls.append(gen)
        tok_sum += gen.total_tokens

        # Step 3: Judge with RAG Triad
        judge = chat_completion(
            [
                {
                    "role": "system",
                    "content": (
                        "Score 1-5 on context_relevance, groundedness, answer_relevance. "
                        'Return ONLY JSON: {"context_relevance": int, "groundedness": int, "answer_relevance": int}'
                    ),
                },
                {"role": "user", "content": f"Question: {q}\nContext: {context}\nAnswer: {gen.content}"},
            ],
            model="fast",
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        all_llm_calls.append(judge)
        tok_sum += judge.total_tokens
        triad = Triad.model_validate_json(judge.content)
        ctx_s.append(triad.context_relevance)
        grd_s.append(triad.groundedness)
        ans_s.append(triad.answer_relevance)

        if args.sleep > 0:
            time.sleep(args.sleep)

    n = len(questions)
    print(
        f"{pipe:<14} | {sum(recs)/n:>5.2f} | {sum(mrrs)/n:>5.2f} | "
        f"{sum(ctx_s)/n:>6.2f} | {sum(grd_s)/n:>6.2f} | {sum(ans_s)/n:>6.2f} | {tok_sum:>6}"
    )

print_total_usage(all_llm_calls)
