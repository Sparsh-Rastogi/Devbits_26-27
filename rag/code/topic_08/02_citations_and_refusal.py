"""Topic 8 - Step 2: Strict Citations & Refusal Guardrails.

Compares a LOOSE prompt vs. a STRICT prompt on:
  1. An answerable question (expects `[file:lines]` citation)
  2. An unanswerable question (expects "I don't know", NOT hallucination!)

Run:
  python rag/code/topic_08/02_citations_and_refusal.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion

RETRIEVED_CONTEXT = """\
[retry.py:1-15] On HTTP 429 RateLimitError, retry_call waits 1.5 * 2**attempt seconds (up to 4 retries).
[cache.py:1-12] DiskCache stores JSON responses in .cache/ keyed by SHA-256 of the request payload.
"""

LOOSE_SYSTEM = "You are a helpful codebase assistant. Answer the user's question."
STRICT_SYSTEM = (
    "You are a strict codebase QA assistant. Answer using ONLY the context below.\n"
    "Rules:\n"
    "1. Cite every factual claim inline using the exact tag like [retry.py:1-15].\n"
    "2. If the context does not contain the answer, reply ONLY: 'I don't know based on the provided context.'"
)

QUESTIONS = [
    ("Answerable", "How many retries does retry_call perform on RateLimitError?"),
    ("Unanswerable", "Which Redis host and port does DiskCache connect to?"),
]

for q_label, question in QUESTIONS:
    print(f"\n==================== {q_label}: {question} ====================")
    for p_label, sys_prompt in [("LOOSE prompt", LOOSE_SYSTEM), ("STRICT prompt", STRICT_SYSTEM)]:
        res = chat_completion(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Context:\n{RETRIEVED_CONTEXT}\n\nQuestion: {question}"},
            ],
            model="fast",
            temperature=0.0,
        )
        print(f"\n[{p_label}] -> {res.content.strip()}")
