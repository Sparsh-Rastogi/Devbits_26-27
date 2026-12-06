# 4. Embeddings & Vector Similarity

Keyword search (`CTRL+F`) fails when a user asks *"how do I reset my login?"* and the document says *"rotating authentication credentials."* **Embeddings** bridge that vocabulary gap by mapping text into dense numeric vectors where **meaning is geometry**.

---

## 1. What Is an Embedding?

An embedding model converts a string of text into a fixed-length vector of floating-point numbers (for `all-MiniLM-L6-v2`, **384 numbers**):

$$\text{"reset password"} \longrightarrow [0.021, -0.048, 0.113, \dots, -0.009] \in \mathbb{R}^{384}$$

- **Local & free:** Groq does not provide an embeddings API, so we run `sentence-transformers` locally on CPU.
- **Normalized vectors:** When embeddings are unit-length ($\|v\| = 1$), **cosine similarity** is just a dot product:

$$\text{cosine}(a, b) = \frac{a \cdot b}{\|a\|\|b\|} \in [-1, 1]$$

Values near `1.0` mean similar meaning; values near `0.0` mean unrelated.

---

## 2. Where Embeddings Shine vs. Where They Fail

| Strength | Failure Mode |
| :--- | :--- |
| Paraphrases (*"car" $\approx$ "automobile"*) | **Exact identifiers** (`get_user_by_id`, error code `ERR_4019`) |
| Natural language query matching a Python docstring | **Negation** (*"is thread-safe"* vs. *"is NOT thread-safe"* score almost identically!) |
| Multilingual or conceptual similarity | Rare acronyms or brand-new internal symbols |

That failure on exact identifiers and error strings is the exact reason we add **BM25 hybrid search** in Topic 10.

---

## Demo: `rag/code/topic_04/`

Walk through the three progressive scripts:

1. **`01_first_embedding.py`** — Embed two sentences locally with `all-MiniLM-L6-v2` and inspect the vector shape and values.
2. **`02_cosine_similarity_matrix.py`** — Compute a pairwise cosine-similarity table across paraphrases, code, and unrelated topics.
3. **`03_semantic_search_failures.py`** — Rank documents for natural-language vs. exact-identifier vs. negated queries to see both strengths and blind spots.

### Run it

```bash
python rag/code/topic_04/01_first_embedding.py
python rag/code/topic_04/02_cosine_similarity_matrix.py
python rag/code/topic_04/03_semantic_search_failures.py
```

*(First run downloads `all-MiniLM-L6-v2`, ~90 MB, once and caches it locally.)*

### Tweak

1. **In `01_first_embedding.py`:** Change `MODEL_NAME = "BAAI/bge-small-en-v1.5"` and compare the embedding dimension (`384`) and run speed.
2. **In `02_cosine_similarity_matrix.py`:** Replace one sentence with a negation (e.g. `"The cache is NOT thread-safe."`) and watch its similarity score against the positive version.
3. **In `03_semantic_search_failures.py`:** Add your own `QUERIES` entry with an exact function name or mixed-language phrase.

### Observe

- Paraphrases score high (`> 0.65`) even when they share almost no words.
- A natural-language query matches a Python function via its docstring/purpose.
- Negation (`not thread-safe`) and exact symbols (`get_user_by_id` vs `fetch_account_record`) often fool pure dense similarity.

### Try this

In `03_semantic_search_failures.py`, search for `"def get_user_by_id"` vs `"function that fetches a user record from Postgres by primary key"` against the snippet list. Compare which scores higher for the exact symbol!
