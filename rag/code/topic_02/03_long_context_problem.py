"""Topic 2 - Step 3: Why Stuffing Long Context Fails at Scale.

In real projects, your docs aren't 3 short paragraphs—they are hundreds of pages.
Here we pad the policy with irrelevant workplace notes (`PAD_REPEATS`) so the
answer is buried in the middle, then compare:
  - Full Padded Document
  - Relevant Snippet Only

Tweak `PAD_REPEATS` (e.g. 0 -> 15 -> 40) and `MODEL` ('fast' vs 'smart')!

Run:
  python rag/code/topic_02/03_long_context_problem.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_total_usage, print_usage

# --- SETTINGS (tweak these!) ---
PAD_REPEATS = 15    # Try 0, 15, 40 to watch prompt_tokens and latency grow
MODEL = "fast"      # Try "fast" vs "smart"
USE_CACHE = True
# -------------------------------

TARGET_SECTION = (
    "Section 2 (Incidents): On-call engineers get $175/week. Sev-1 incidents must be "
    "paged in #incident-bridge-alpha within 8 minutes, with a postmortem in LedgerOps "
    "within 36 hours."
)

FILLER = (
    "Appendix Note: Breakroom espresso machines are descaled every Tuesday at 2 PM. "
    "Ceramic mugs go on the upper dishwasher rack. Dock deliveries require 24h notice.\n"
)

# Bury the target section right in the middle of irrelevant filler
half = PAD_REPEATS // 2
padded_document = (FILLER * half) + "\n" + TARGET_SECTION + "\n\n" + (FILLER * (PAD_REPEATS - half))

QUESTION = "For a Sev-1 incident, which Slack channel is paged, how fast, and where is the postmortem filed?"
SYSTEM = "Answer using ONLY the policy text below. Quote exact channels, times, and tools."

results = []
for label, context in [("Full Padded Doc", padded_document), ("Snippet Only", TARGET_SECTION)]:
    res = chat_completion(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Policy:\n{context}\n\nQuestion: {QUESTION}"},
        ],
        model=MODEL,
        temperature=0.0,
        use_cache=USE_CACHE,
    )
    results.append(res)
    print(f"\n=== {label} ({len(context)} chars) ===")
    print(res.content.strip())
    print_usage(res, label)

print_total_usage(results)
