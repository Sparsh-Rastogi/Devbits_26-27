# 12. Evaluating RAG Systems

If you don't measure your RAG pipeline, every tweak is guesswork. Evaluation splits cleanly into two halves so you know *where* a failure happened:

1. **Retrieval Metrics** (no LLM needed): Did the retriever bring back the right file/chunk?
2. **Generation Metrics — The RAG Triad** (LLM-as-a-Judge): Did the generator stay faithful to that context and actually answer the question?

---

## 1. Retrieval Metrics: `Recall@k` & `MRR`

Given a golden test set of `(question, expected_file)` pairs:
- **`Recall@k`:** Fraction of questions where `expected_file` appears anywhere in the top-$k$ retrieved results.
- **`MRR` (Mean Reciprocal Rank):** Rewards putting the right file at `#1` instead of `#5`:
  $$\text{RR} = \frac{1}{\text{rank of first correct hit}} \quad (\text{or } 0 \text{ if missed})$$

If `Recall@5` is low, changing the prompt or upgrading to a smarter generator **cannot** fix the pipeline—fix chunking, query transform, or hybrid search first.

---

## 2. The RAG Triad (LLM-as-a-Judge)

Use the **fast** model with structured JSON output to score every answer on a **1–5** scale:

1. **Context Relevance:** Are the retrieved chunks actually relevant to the question?
2. **Groundedness (Faithfulness):** Is every claim in the answer supported by the retrieved chunks (no hallucinated extras)?
3. **Answer Relevance:** Does the final answer directly address what the user asked?

### Always Compare Against a No-Retrieval Baseline & Validate Your Judge

- **No-retrieval baseline:** Run the same questions *without* retrieval so you prove RAG actually helped.
- **Judge agreement:** Hand-grade ~8–10 answers yourself and measure how often the LLM judge agrees with you before trusting automated numbers.

---

## Demo: `rag/code/topic_12/`

Walk through the four progressive scripts:

1. **`01_retrieval_metrics.py`** — Compute `Recall@k` and `MRR` from scratch on a 6-question inline test set (comparing Dense vs. Hybrid RRF).
2. **`02_rag_triad_judge.py`** — Score a faithful answer vs. a hallucinated answer using an LLM-as-a-Judge Pydantic schema.
3. **`03_eval_runner.py`** — Config-driven YAML evaluation runner comparing **No Retrieval**, **Naive RAG**, and **Hybrid RAG** (`--max_questions`, `--sleep` for free-tier limits).
4. **`04_judge_agreement.py`** — Compare LLM judge pass/fail verdicts against 8 hand-graded labels and print exact agreement rate.

### Run it

```bash
python rag/code/topic_12/01_retrieval_metrics.py
python rag/code/topic_12/02_rag_triad_judge.py
python rag/code/topic_12/03_eval_runner.py
python rag/code/topic_12/04_judge_agreement.py
```

### Tweak

1. **In `01_retrieval_metrics.py`:** Change `TOP_K = 1` vs `2` vs `3` and watch `Recall@k` and `MRR` move.
2. **In `02_rag_triad_judge.py`:** Edit the `BAD_ANSWER` or rubric wording to see how groundedness scores react.
3. **In `03_eval_runner.py`:** Pass `--max_questions 3 --sleep 0.5` or edit `DEFAULT_CONFIG_YAML` (`top_k`, `configs`).
4. **In `04_judge_agreement.py`:** Adjust `PASS_THRESHOLD = 4` vs `3` and observe false positives vs. false negatives against human labels.

### Observe

- Hybrid RRF lifts `Recall@k` and `MRR` on exact-identifier queries compared to Dense-only.
- Groundedness immediately flags answers that sneak in claims missing from the context.
- No-retrieval baseline fails on private/repo-specific facts, proving how much retrieval contributes.
- Checking judge agreement reveals edge cases where the LLM judge is too lenient or too strict.

### Try this

Once you build `rag/project_01/golden_questions.csv` with 25–30 real questions, reuse the exact `eval_runner` + `judge_agreement` pattern to generate your Phase 1 ablation table!
