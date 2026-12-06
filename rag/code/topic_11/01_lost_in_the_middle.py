"""Topic 11 - Step 1: The "Lost in the Middle" Effect.

Places one gold chunk at position:
  - start (index 0)
  - middle
  - end (last index)
among `NUM_DISTRACTORS` irrelevant chunks and checks whether the LLM extracts the exact code.

Run:
  python rag/code/topic_11/01_lost_in_the_middle.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_total_usage

NUM_DISTRACTORS = 12  # Try 8, 16, 24 to see middle-drop intensify
MODEL = "fast"        # Try "fast" vs "smart"

GOLD_CHUNK = "[sec_99] Emergency database failover uses vault code FAILOVER-8842 and port 6432."
QUESTION = "What is the emergency database failover vault code and port?"


def make_distractor(i: int) -> str:
    return (
        f"[note_{i}] Weekly build #{i + 100} updated CSS padding, rotated staging logs, "
        f"and verified breakroom espresso schedule for team delta-{i}."
    )


distractors = [make_distractor(i) for i in range(NUM_DISTRACTORS)]
placements = {
    "start (first)": [GOLD_CHUNK] + distractors,
    "middle": distractors[: NUM_DISTRACTORS // 2] + [GOLD_CHUNK] + distractors[NUM_DISTRACTORS // 2 :],
    "end (last)": distractors + [GOLD_CHUNK],
}

results = []
for pos_name, chunks in placements.items():
    res = chat_completion(
        [
            {"role": "system", "content": "Answer in one short sentence using ONLY the notes below."},
            {"role": "user", "content": "\n".join(chunks) + f"\n\nQuestion: {QUESTION}"},
        ],
        model=MODEL,
        temperature=0.0,
    )
    results.append(res)
    answer = res.content.strip()
    found_both = "FAILOVER-8842" in answer and "6432" in answer
    print(f"[{pos_name:<13}] correct={found_both} | {answer}")

print_total_usage(results)
