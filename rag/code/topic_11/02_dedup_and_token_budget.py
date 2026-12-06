"""Topic 11 - Step 2: Deduplication, Token Budget & Edge-First Ordering.

Given retrieved chunks (containing duplicates from multi-query/overlap):
  1. Remove exact/near duplicates
  2. Pack chunks up to `MAX_CONTEXT_CHARS`
  3. Optionally reorder so top chunks sit at the start and end (avoiding the middle!)

Run:
  python rag/code/topic_11/02_dedup_and_token_budget.py
"""

MAX_CONTEXT_CHARS = 260
REORDER_EDGE_FIRST = True

# Simulated noisy top-k list (chunk text, relevance score)
RETRIEVED = [
    ("[retry.py:1-5] Exponential backoff sleeps 1.5 * 2**attempt seconds on 429.", 0.92),
    ("[retry.py:1-5] Exponential backoff sleeps 1.5 * 2**attempt seconds on 429.", 0.89),  # duplicate!
    ("[cache.py:1-4] DiskCache stores completions in .cache/ by SHA-256 hash.", 0.84),
    ("[auth.py:1-4] verify_jwt() validates HS256 token signatures and expiry.", 0.78),
    ("[loader.py:1-4] FileLoader skips .git, .venv, and node_modules folders.", 0.71),
]

# Step 1: Deduplicate while keeping order
seen = set()
deduped = []
for text, score in RETRIEVED:
    key = text.strip().lower()
    if key not in seen:
        seen.add(key)
        deduped.append((text, score))

# Step 2: Enforce character/token budget
packed = []
used_chars = 0
for text, score in deduped:
    if used_chars + len(text) > MAX_CONTEXT_CHARS:
        continue
    packed.append((text, score))
    used_chars += len(text)

# Step 3: Edge-first ordering (puts #1 at start, #2 at end, #3 near start, etc.)
if REORDER_EDGE_FIRST and len(packed) > 2:
    left, right = [], []
    for idx, item in enumerate(packed):
        (left if idx % 2 == 0 else right).append(item)
    packed = left + list(reversed(right))

print(f"Input chunks: {len(RETRIEVED)} -> Deduped: {len(deduped)} -> Packed ({used_chars}/{MAX_CONTEXT_CHARS} chars):")
for rank, (text, score) in enumerate(packed, start=1):
    print(f"  pos {rank} (score={score:.2f}): {text}")
