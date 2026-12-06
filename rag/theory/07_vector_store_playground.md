# 7. Vector Databases & Metadata Filtering

In Topic 4 you compared vectors in memory using `numpy`. As soon as your corpus grows across dozens of files, you want a **vector database** like **Chroma** (or FAISS) that stores chunks, embeddings, and **metadata** together so you can both search by meaning and pre-filter by attributes.

---

## 1. What Chroma Stores per Chunk

Every item in a Chroma collection has four parts:
- **`id`:** Unique string ID (e.g. `auth.py:12-30`).
- **`document`:** The raw chunk text.
- **`embedding`:** The dense vector (we pass our local `SentenceTransformer` embeddings explicitly so we never rely on hidden defaults).
- **`metadata`:** Key-value pairs like `{"file_path": "src/auth/jwt.py", "language": "python", "start_line": 12, "end_line": 30}`.

---

## 2. Why Metadata Filtering Matters

Pure semantic search returns *everything* conceptually related—including outdated docs, tests, or frontend JS when you only asked about Python auth code.

**Pre-filtering** (`where={"language": "python"}`) narrows the candidate pool *before* ranking similarity:
- Cuts irrelevant noise from tests, docs, or other languages.
- Prevents cross-tenant or cross-repo leakage.
- Warning: overly strict filters return **0 results**—always handle empty results cleanly.

---

## Demo: `rag/code/topic_07/`

Walk through the three progressive scripts:

1. **`01_chroma_basics.py`** — Create an in-memory Chroma collection, store 6 chunks with explicit embeddings, and run a semantic query.
2. **`02_metadata_filtering.py`** — Filter queries by `language` and `folder`, and observe both noise removal and empty results when a filter is too strict.
3. **`03_index_folder_repo.py`** — Index any folder or repo (`--path`, defaulting to `rag/code`) into Chroma and query with `--k`, `--language`, and `--path_prefix`.

### Run it

```bash
python rag/code/topic_07/01_chroma_basics.py
python rag/code/topic_07/02_metadata_filtering.py
python rag/code/topic_07/03_index_folder_repo.py --query "how does retry backoff work?"
```

### Tweak

1. **In `01_chroma_basics.py`:** Change `TOP_K = 2` vs `5` and inspect the distance scores (`distances`).
2. **In `02_metadata_filtering.py`:** Try changing `where={"language": "python"}` to `where={"language": "rust"}` to see an empty-result response.
3. **In `03_index_folder_repo.py`:**
   ```bash
   python rag/code/topic_07/03_index_folder_repo.py --path rag --query "temperature" --language markdown
   python rag/code/topic_07/03_index_folder_repo.py --path rag --query "retry backoff" --path_prefix rag/code/topic_01
   ```

### Observe

- Lower Chroma cosine distance (`0.0` = identical) means higher similarity.
- Metadata filters eliminate irrelevant matches from other file types or folders.
- Strict filters (`--path_prefix` or nonexistent language) yield 0 hits rather than falling back silently.

### Try this

Point `03_index_folder_repo.py` at the entire `rag/` folder (`--path rag`) with `--query "PTO carryover"`, then run it once unfiltered and once with `--language python` vs `--language markdown`.
