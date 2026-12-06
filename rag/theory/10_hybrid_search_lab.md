# 10. Hybrid Search & Reranking

Dense embeddings excel at meaning and paraphrases, while classic lexical search (**BM25**) excels at exact words, function names, and error codes (`ERR_AUTH_4019`). Combining both and rescoring with a **cross-encoder reranker** is one of the highest-ROI upgrades in RAG.

---

## 1. The Two-Stage Retrieval Funnel

```text
Query ──┬──► BM25 (exact keywords)  ──┐
        │                             ├──► RRF Fusion (top 10-20) ──► Cross-Encoder Reranker ──► Top 3-5
        └──► Dense (semantic meaning) ┘
```

1. **BM25 (`rank-bm25`):** Scores exact token overlap with TF-IDF + length normalization. Instant, zero GPU needed, unbeatable on exact error strings and symbol names.
2. **Reciprocal Rank Fusion (RRF):** Merges ranked lists without needing compatible score scales:
   $$\text{RRF}(d) = \sum_{r \in \text{retrievers}} \frac{1}{k + \text{rank}_r(d)} \quad (k = 60 \text{ typical})$$
3. **Cross-Encoder Reranker:** A bi-encoder embeds query and document *separately*; a cross-encoder reads `(query, document)` **together** with full cross-attention. Too slow to run over 10,000 chunks—so we run it only on the top 10–20 RRF candidates!

---

## Demo: `rag/code/topic_10/`

Walk through the three progressive scripts:

1. **`01_bm25_vs_dense.py`** — Compare BM25-only vs. Dense-only on a conceptual query and an exact error-code query (`ERR_AUTH_4019`).
2. **`02_hybrid_rrf.py`** — Fuse BM25 + Dense rankings in ~15 lines using Reciprocal Rank Fusion.
3. **`03_cross_encoder_rerank.py`** — Rescore fused candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` and print all 4 rankings side-by-side plus reranker latency.

### Run it

```bash
python rag/code/topic_10/01_bm25_vs_dense.py
python rag/code/topic_10/02_hybrid_rrf.py
python rag/code/topic_10/03_cross_encoder_rerank.py
```

*(First run of Step 3 downloads `cross-encoder/ms-marco-MiniLM-L-6-v2`, ~90 MB, once and caches it locally.)*

### Tweak

1. **In `01_bm25_vs_dense.py`:** Add your own exact symbol or conceptual query to `QUERIES`.
2. **In `02_hybrid_rrf.py`:** Change `RRF_K = 60` to `10` or give Dense/BM25 unequal weights (`w_bm25`, `w_dense`).
3. **In `03_cross_encoder_rerank.py`:** Change `CANDIDATES_TO_RERANK = 6` vs `3` and measure reranker latency.

### Observe

- BM25 wins on exact identifiers (`ERR_AUTH_4019`, `verify_jwt_hmac`), while Dense wins on paraphrased questions (*"how do we stop abusive traffic?"*).
- RRF merges both signals cleanly without tuning raw cosine vs. BM25 score scales.
- The cross-encoder consistently promotes the single most directly relevant chunk to `#1` at a small (~30–150 ms) CPU latency cost.

### Try this

In `03_cross_encoder_rerank.py`, test the negated query `"which component is NOT safe for multiple processes?"` and check whether the cross-encoder separates `"NOT thread-safe"` from `"IS thread-safe"` better than pure dense search did in Topic 4!
