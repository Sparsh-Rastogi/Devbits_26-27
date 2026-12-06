"""Topic 12 - Step 2: The RAG Triad via LLM-as-a-Judge.

Uses the fast model + Pydantic to score two candidate answers (one grounded,
one hallucinated) on Context Relevance, Groundedness, and Answer Relevance (1-5).

Run:
  python rag/code/topic_12/02_rag_triad_judge.py
"""

import sys
from pathlib import Path

from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_total_usage


class TriadScore(BaseModel):
    context_relevance: int = Field(ge=1, le=5)
    groundedness: int = Field(ge=1, le=5)
    answer_relevance: int = Field(ge=1, le=5)
    reason: str


QUESTION = "How long does retry_call sleep on RateLimitError and how many retries does it try?"
CONTEXT = "[retry.py:1-15] On HTTP 429 RateLimitError, retry_call waits 1.5 * 2**attempt seconds for up to 4 retries."

CANDIDATES = {
    "Faithful answer": "retry_call waits 1.5 * 2**attempt seconds on HTTP 429 RateLimitError and tries up to 4 retries [retry.py:1-15].",
    "Hallucinated answer": "retry_call waits 5 seconds flat and retries 10 times before logging to Datadog.",
}

JUDGE_PROMPT = (
    "You are an impartial RAG evaluator. Score 1 (terrible) to 5 (perfect) on:\n"
    "- context_relevance: does Context help answer Question?\n"
    "- groundedness: are ALL claims in Answer directly supported by Context?\n"
    "- answer_relevance: does Answer address Question?\n"
    'Return ONLY JSON: {"context_relevance": int, "groundedness": int, "answer_relevance": int, "reason": str}'
)

results = []
for label, answer in CANDIDATES.items():
    res = chat_completion(
        [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"Question: {QUESTION}\nContext: {CONTEXT}\nAnswer: {answer}"},
        ],
        model="fast",
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    results.append(res)
    grade = TriadScore.model_validate_json(res.content)
    print(f"\n=== {label} ===")
    print(grade.model_dump_json(indent=2))

print_total_usage(results)
