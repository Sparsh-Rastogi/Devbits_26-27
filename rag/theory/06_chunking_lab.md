# 6. Chunking Strategies

Embedding an entire 500-line file as one vector washes out specific details, while embedding single lines destroys context. **Chunking** splits documents into retrieval-sized pieces that balance precision with surrounding context.

---

## 1. Three Common Chunking Strategies

| Strategy | How It Splits | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **Fixed-size** | Every `N` characters/tokens with `overlap` | Trivial to implement; uniform sizes | Cuts right through sentences, paragraphs, and Python functions |
| **Recursive** | Tries coarse separators first (`\nclass `, `\ndef `, `\n\n`, `\n`, `" "`) | Respects natural breaks when chunks fit | Still guesses boundaries on complex nested code |
| **Code-aware (`tree-sitter`)** | Parses the syntax tree (AST) and extracts whole functions and classes | Never slices a function in half; gives exact `symbol`, `start_line`, `end_line` | Needs a grammar per language; huge functions still need splitting |

---

## 2. Size, Overlap & Line Metadata

- **`chunk_size` (typically `300–1000` chars or `200–500` tokens):** Smaller chunks improve precision on lookups; larger chunks preserve surrounding explanation.
- **`overlap` (typically `10–20%`):** Repeats boundary text across adjacent chunks so an answer straddling a boundary isn't lost—at the cost of storing duplicate content.
- **`start_line` / `end_line`:** Always store line numbers alongside each chunk so your RAG system can emit exact, clickable code citations (`auth.py:14-29`).

---

## Demo: `rag/code/topic_06/`

Walk through the three progressive scripts on a sample Python file:

1. **`01_fixed_size_chunking.py`** — Slice code into fixed character windows with overlap and watch functions get cut mid-body.
2. **`02_recursive_chunking.py`** — Split using hierarchical separators (`\nclass `, `\ndef `, `\n\n`, `\n`) and track `start_line` / `end_line`.
3. **`03_treesitter_code_chunking.py`** — Parse the Python AST with `tree-sitter` to extract clean function/class chunks and compare all 3 strategies in a summary table.

### Run it

```bash
python rag/code/topic_06/01_fixed_size_chunking.py
python rag/code/topic_06/02_recursive_chunking.py
python rag/code/topic_06/03_treesitter_code_chunking.py
```

### Tweak

1. **In `01_fixed_size_chunking.py`:** Change `CHUNK_SIZE = 160` -> `300` and `OVERLAP = 0` -> `40` to observe duplicate overlap text and total chunk count.
2. **In `02_recursive_chunking.py`:** Adjust `MAX_CHUNK_CHARS` or reorder `SEPARATORS` and see how boundaries shift.
3. **In `03_treesitter_code_chunking.py`:** Pass `--file rag/code/common.py` to test AST chunking on a real file in this repo!

### Observe

- Fixed-size chunking routinely breaks right inside a `def` body.
- Recursive chunking keeps short functions intact when `MAX_CHUNK_CHARS` fits them.
- `tree-sitter` cleanly extracts `symbol`, `start_line`, and `end_line` directly from syntax nodes—zero regex guesswork.

### Try this

Run `03_treesitter_code_chunking.py --file rag/code/common.py` and verify that every reported `start_line`–`end_line` matches the actual lines in `common.py`.
