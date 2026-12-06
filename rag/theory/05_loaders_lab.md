# 5. Document Loading & Parsing

"Garbage in, garbage out" starts before embeddings or prompts—right at **file ingestion**. If you index lockfiles, minified JS bundles, `.git` objects, or garbled PDF tables, your retriever wastes quota and surfaces junk.

---

## 1. Ingestion Rules for Repositories & Docs

When loading a repository or folder:
1. **Filter directories early:** Skip `.git/`, `node_modules/`, `.venv/`, `__pycache__/`, `dist/`, `build/`, `.cache/`.
2. **Skip lockfiles & binaries:** Ignore `package-lock.json`, `poetry.lock`, `uv.lock`, images, compiled binaries, and files above a sensible `MAX_FILE_KB` limit (e.g. `200 KB`).
3. **Preserve file metadata:** Always keep `file_path` and `language` / extension—later topics use them for filtering and citations.

---

## 2. Why PDFs Are Trickier Than Markdown

Markdown and `.py` files are already clean UTF-8 text with clear structure (`#` headings, `def`, `class`).

PDFs, by contrast, store **drawing coordinates**, not logical paragraphs or tables:
- **Two-column layouts** often interleave left and right column lines.
- **Tables** frequently lose row/column alignment when extracted naively with `pypdf`.
- **Headers/footers** repeat on every page and pollute chunks.

Always inspect extracted text before indexing PDFs!

---

## Demo: `rag/code/topic_05/`

Walk through the three progressive scripts:

1. **`01_load_markdown_and_code.py`** — Walk a folder (defaults to `rag/`) and extract `.md` and `.py` files with basic character/line stats.
2. **`02_ignore_junk_files.py`** — Apply directory, extension, lockfile, and `MAX_FILE_KB` filters and compare corpus size before vs. after.
3. **`03_pdf_parsing_gotchas.py`** — Generate a tiny sample PDF with a 2-column table in memory (or pass your own file with `--pdf`) and inspect how `pypdf` extracts it.

### Run it

```bash
python rag/code/topic_05/01_load_markdown_and_code.py
python rag/code/topic_05/02_ignore_junk_files.py
python rag/code/topic_05/03_pdf_parsing_gotchas.py
python rag/code/topic_05/03_pdf_parsing_gotchas.py --pdf path/to/your.pdf
```

### Tweak

1. **In `01_load_markdown_and_code.py`:** Pass `--path .` (or any local repo folder) to scan a different directory.
2. **In `02_ignore_junk_files.py`:** Change `MAX_FILE_KB = 5` vs `200` or remove `.venv` from `IGNORE_DIRS` and see how junk files inflate the total characters.
3. **In `03_pdf_parsing_gotchas.py`:** Drop any PDF into the repo and pass `--pdf your_file.pdf` (or call `parse_user_pdf()` directly) to compare `plain` vs `layout` extraction on real tables or multi-column papers.

### Observe

- Filtering `.venv/`, `.git/`, lockfiles, and oversized files dramatically shrinks the corpus without losing real documentation or source code.
- Naive PDF extraction collapses or scrambles column spacing in tables unless layout mode or a specialized parser is used.

### Try this

Point `02_ignore_junk_files.py` at the repository root (`--path .`) and check how many files live inside `.venv/` or `.git/` compared to your actual code in `rag/`!
