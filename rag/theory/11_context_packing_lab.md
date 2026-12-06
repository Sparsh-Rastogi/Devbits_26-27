# 11. Context Packing & Hierarchical Retrieval

Better retrieval does not help if you stuff chunks into the prompt carelessly. How you **order, deduplicate, budget, and summarize** context determines whether the LLM actually uses what you retrieved.

---

## 1. "Lost in the Middle" & Context Packing

Research (Liu et al., 2023) showed that LLMs pay strongest attention to tokens at the **beginning** and **end** of a long prompt—and frequently drop facts buried in the **middle**.

Practical context-packing habits:
1. **Deduplicate overlapping chunks:** Multi-query expansion and overlapping windows often return near-identical text—strip duplicates so you don't waste context budget.
2. **Enforce a token/character budget:** Stop packing chunks once `MAX_CONTEXT_CHARS` is reached instead of blindly stuffing `k=20`.
3. **Order deliberately:** Put the highest-ranked chunk first (or alternate best chunks at start and end).

---

## 2. Why Architecture Questions Need a Repo Map

Chunk retrieval finds **local facts** (*"What does `retry_call` sleep for?"*), but fails on **global questions** (*"How is this repository organized?"*) because no single 30-line chunk describes the whole tree.

**Hierarchical retrieval** fixes this by injecting a compact **Repo Map** (directory tree + 1-line summary per file) at the top of the prompt alongside retrieved code chunks.

*(Note: When a single fixed retrieve-then-answer pass still isn't enough—e.g. multi-step verification or dynamic routing—we move into **Corrective / Agentic RAG** in Phase 2.)*

---

## Demo: `rag/code/topic_11/`

Walk through the three progressive scripts:

1. **`01_lost_in_the_middle.py`** — Place a target fact at position **first**, **middle**, and **last** among `k=9` chunks and measure accuracy.
2. **`02_dedup_and_token_budget.py`** — Remove duplicate/near-duplicate chunks, enforce a character budget, and compare naive vs. packed context size.
3. **`03_repo_map_hierarchical.py`** — Toggle `--repo_map` OFF vs. ON and ask `"How is this repo structured and where do demos live?"`

### Run it

```bash
python rag/code/topic_11/01_lost_in_the_middle.py
python rag/code/topic_11/02_dedup_and_token_budget.py
python rag/code/topic_11/03_repo_map_hierarchical.py
python rag/code/topic_11/03_repo_map_hierarchical.py --repo_map
```

### Tweak

1. **In `01_lost_in_the_middle.py`:** Increase `NUM_DISTRACTORS = 8` to `20` and try `MODEL = "fast"` vs `"smart"`.
2. **In `02_dedup_and_token_budget.py`:** Lower `MAX_CONTEXT_CHARS = 220` and toggle `REORDER_EDGE_FIRST = True/False`.
3. **In `03_repo_map_hierarchical.py`:** Pass `--path rag/code` and ask a global question with `--repo_map` off vs. on.

### Observe

- As distractor count grows, accuracy tends to dip when the gold chunk sits in the middle.
- Deduplicating + budgeting keeps prompts small and avoids repeating overlapping lines.
- Without `--repo_map`, global architecture questions only see 3 random chunks and miss the big picture; with `--repo_map`, the model describes the exact folder structure accurately.

### Try this

Run `03_repo_map_hierarchical.py --repo_map --question "Which file handles retry backoff and which folders hold topic demos?"` and inspect the generated repo map printed above the answer.
