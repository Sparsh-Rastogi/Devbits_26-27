# 8. Standard (Naive) RAG Pipeline

You now have all the building blocks of a complete **baseline RAG pipeline**:

$$\text{Load \& Chunk} \longrightarrow \text{Embed \& Index} \longrightarrow \text{Retrieve Top-}k \longrightarrow \text{Augment Prompt} \longrightarrow \text{Generate with Citations}$$

This simple retrieve-then-generate pipeline is called **Naive RAG**. Every advanced technique in Topics 9–11 (query rewriting, hybrid search, reranking, context packing) is measured against this baseline.

---

## 1. Two Golden Rules of RAG Generation

1. **Require inline citations:** Force the model to attach `[file_path:start-end]` to every claim so a developer can verify the answer in one click.
2. **Enforce refusal on unanswerable questions:** Without a strict rule (*"If the context does not contain the answer, say 'I don't know'"*), the LLM will blend retrieved chunks with its own guesses and produce confident hallucinations.

Remember: **answer quality tracks retrieval quality.** If top-$k$ misses the right chunk, even the best generator cannot succeed.

---

## Demo: `rag/code/topic_08/`

Walk through the three progressive scripts:

1. **`01_basic_rag.py`** — Minimal end-to-end RAG over 5 inline chunks (embed -> retrieve -> generate).
2. **`02_citations_and_refusal.py`** — Compare a **loose** prompt vs. a **strict citation + refusal** prompt on both an answerable and an unanswerable question.
3. **`03_naive_rag_cli.py`** — Interactive CLI (or single-shot `--question`) indexing any folder (`--path`, defaulting to `rag/theory`) and answering with inline `[file:lines]` citations.

### Run it

```bash
python rag/code/topic_08/01_basic_rag.py
python rag/code/topic_08/02_citations_and_refusal.py
python rag/code/topic_08/03_naive_rag_cli.py --question "When does finish_reason become length?"
```

Or start the interactive chat loop:

```bash
python rag/code/topic_08/03_naive_rag_cli.py --show_context
```

### Tweak

1. **In `01_basic_rag.py`:** Change `TOP_K = 1` vs `3` or edit `QUESTION`.
2. **In `02_citations_and_refusal.py`:** Notice how the loose prompt guesses when asked about something missing from the chunks, while the strict prompt refuses cleanly.
3. **In `03_naive_rag_cli.py`:**
   ```bash
   python rag/code/topic_08/03_naive_rag_cli.py --path rag/code --k 4 --show_context --question "How does common.py cache responses?"
   ```

### Observe

- Even 40 lines of code produces a working cited RAG system.
- Unanswerable questions trigger confident guesses under a loose prompt until you explicitly enforce refusal.
- Seeing `--show_context` makes it obvious immediately whether a failure came from **retrieval** (wrong chunks) or **generation** (right chunks, bad answer).

### Try this

Run `03_naive_rag_cli.py --path rag/code --show_context` and ask 3 questions: one lookup question, one conceptual question, and one unanswerable question (e.g. `"Does common.py support Anthropic?"`). Note where Naive RAG fails—you'll fix those failure modes in Topics 9–11.
