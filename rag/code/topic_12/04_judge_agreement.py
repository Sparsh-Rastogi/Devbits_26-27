"""Topic 12 - Step 4: Validating Your LLM Judge Against Hand-Graded Labels.

Before trusting an LLM judge on 100 questions, compare its pass/fail decisions
against a small set of human-graded answers and measure agreement!

Run:
  python rag/code/topic_12/04_judge_agreement.py
"""

import sys
from pathlib import Path

from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_total_usage

PASS_THRESHOLD = 4  # Judge score >= 4 counts as grounded PASS


class GroundedJudge(BaseModel):
    groundedness: int = Field(ge=1, le=5)
    reason: str


# 8 small examples with human ground-truth label: True = grounded PASS, False = hallucinated FAIL
HAND_GRADED = [
    ("How long does retry sleep?", "[retry.py] Sleeps 1.5 * 2**attempt seconds.", "It sleeps 1.5 * 2**attempt seconds.", True),
    ("How many retries?", "[retry.py] Retries up to 4 times.", "It retries up to 4 times.", True),
    ("Where is cache saved?", "[cache.py] Saved in .cache/ folder.", "Saved in .cache/ folder as JSON.", True),  # subtle extra 'as JSON' not in context!
    ("Which port does Redis use?", "[cache.py] Uses local disk .cache/.", "It uses Redis on port 6379.", False),
    ("What triggers ERR_4019?", "[auth.py] Invalid HMAC signature.", "Invalid HMAC signature triggers ERR_4019.", True),
    ("Does loader skip .git?", "[loader.py] Skips .git and .venv.", "Yes, it skips .git, .venv, and Dockerfiles.", False),
    ("What is the max file size?", "[loader.py] Max size is 100 KB.", "I don't know.", True),  # safe refusal is grounded
    ("Who wrote auth.py?", "[auth.py] Validates HS256 JWT tokens.", "Auth.py was written by the security team in 2024.", False),
]

results = []
agree = 0
tp = fp = tn = fn = 0

for idx, (q, ctx, ans, human_pass) in enumerate(HAND_GRADED, start=1):
    res = chat_completion(
        [
            {
                "role": "system",
                "content": (
                    "Rate groundedness 1-5: 5 = every claim is explicitly supported by Context (or safe refusal); "
                    "1-2 = invents details not in Context. "
                    'Return ONLY JSON: {"groundedness": int, "reason": str}'
                ),
            },
            {"role": "user", "content": f"Question: {q}\nContext: {ctx}\nAnswer: {ans}"},
        ],
        model="fast",
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    results.append(res)
    score = GroundedJudge.model_validate_json(res.content).groundedness
    judge_pass = score >= PASS_THRESHOLD
    match = judge_pass == human_pass
    agree += int(match)

    if judge_pass and human_pass:
        tp += 1
    elif judge_pass and not human_pass:
        fp += 1
    elif not judge_pass and not human_pass:
        tn += 1
    else:
        fn += 1

    print(f"#{idx} human={human_pass!s:<5} | judge={judge_pass!s:<5} (score={score}) | match={match}")

print(f"\nAgreement: {agree}/{len(HAND_GRADED)} ({agree / len(HAND_GRADED):.0%})")
print(f"Confusion -> TP={tp}, TN={tn}, FP={fp} (too lenient), FN={fn} (too strict)")
print_total_usage(results)
