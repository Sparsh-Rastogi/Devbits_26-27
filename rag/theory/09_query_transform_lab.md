# 9. Query Transformation

Users rarely type crisp search queries. They ask vague questions like *"why does it fail when Groq tells me to slow down?"* when the codebase says `RateLimitError` and `exponential backoff`. **Query transformation** uses a fast LLM call *before* retrieval to bridge that gap.

---

## 1. Three Core Query Transformations

| Technique | How It Works | Best For | Trade-Off |
| :--- | :--- | :--- | :--- |
| **Query Rewrite** | Rephrases vague/conversational text into a clean search query | Typos, pronouns, vague wording | Can slightly drift if the original query was already exact |
| **Multi-Query Expansion** | Generates 3–4 complementary sub-queries, retrieves for each, and takes the union | Broad or multi-part questions | More retrieval calls; slightly more noise |
| **HyDE** *(Hypothetical Document Embeddings)* | Asks the LLM to draft a fake ideal answer/snippet, then embeds **that** instead of the question | Asymmetric search (short question vs. long technical docs/code) | Extra generation tokens; risky if the LLM invents wrong jargon |

**Important rule:** Query transformation helps *vague* queries—and can sometimes **hurt** already-exact queries (like an exact function name). Always measure `recall@k` instead of guessing.

---

## Demo: `rag/code/topic_09/`

Walk through the three progressive scripts:

1. **`01_query_rewrite.py`** — Rewrite a vague conversational question with the fast model and compare raw vs. rewritten retrieval.
2. **`02_multi_query_expansion.py`** — Expand one broad question into 3 focused search queries and merge unique hits.
3. **`03_hyde_and_compare.py`** — Run **Raw**, **Rewrite**, **Multi-Query**, and **HyDE** across a 5-question inline benchmark and print `recall@2` + token usage for each strategy.

### Run it

```bash
python rag/code/topic_09/01_query_rewrite.py
python rag/code/topic_09/02_multi_query_expansion.py
python rag/code/topic_09/03_hyde_and_compare.py
```

### Tweak

1. **In `01_query_rewrite.py`:** Replace `VAGUE_QUERY` with a precise symbol like `"RateLimitError"` to see when rewriting helps vs. isn't needed.
2. **In `02_multi_query_expansion.py`:** Change `NUM_QUERIES = 3` to `5` and watch how many unique chunks get pulled in.
3. **In `03_hyde_and_compare.py`:** Edit `HYDE_MAX_TOKENS = 80` vs `200` and compare HyDE's recall@2 and latency/token cost.

### Observe

- Raw embedding search often misses vague conversational queries.
- Multi-query increases recall by covering multiple angles of a question.
- HyDE translates a user question into document-style vocabulary, improving similarity to technical chunks at the cost of one fast LLM call.

### Try this

In `03_hyde_and_compare.py`, add 2 more exact-identifier questions to `BENCHMARK` (like `"What does ERR_429_QUOTA mean?"`) and see whether `raw` beats `rewrite` / `hyde` on exact identifiers!
