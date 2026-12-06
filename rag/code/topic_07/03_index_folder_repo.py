"""Topic 7 - Step 3: Index Any Folder or Repo Into Chroma & Query With Filters.

Walks `--path` (default: `rag/code`), chunks `.py`/`.md` files by line blocks,
stores `file_path`, `language`, `start_line`, `end_line` in Chroma, and runs a query.

Run:
  python rag/code/topic_07/03_index_folder_repo.py --query "disk cache"
  python rag/code/topic_07/03_index_folder_repo.py --path rag --query "temperature" --language markdown
"""

import argparse
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

EXT_TO_LANG = {".py": "python", ".md": "markdown"}
IGNORE_DIRS = {".git", ".venv", "__pycache__", ".cache", "node_modules", "chroma_db"}

parser = argparse.ArgumentParser(description="Index a folder into Chroma and query with filters.")
parser.add_argument("--path", default="rag/code", help="Folder to index (default: rag/code).")
parser.add_argument("--query", default="retry backoff and cache", help="Search query.")
parser.add_argument("--k", type=int, default=4, help="Number of results (default: 4).")
parser.add_argument("--language", default=None, help="Filter by language: python | markdown.")
parser.add_argument("--path_prefix", default=None, help="Only keep hits whose file_path starts with this prefix.")
args = parser.parse_args()

# Step 1: Load and chunk files into ~25-line blocks with line metadata
chunks = []
for file_path in sorted(Path(args.path).rglob("*")):
    if not file_path.is_file() or any(d in IGNORE_DIRS for d in file_path.parts):
        continue
    lang = EXT_TO_LANG.get(file_path.suffix.lower())
    if not lang:
        continue

    lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for start in range(0, len(lines), 25):
        block = "\n".join(lines[start : start + 25]).strip()
        if not block:
            continue
        chunks.append({
            "id": f"{file_path.as_posix()}:{start + 1}",
            "text": block,
            "file_path": file_path.as_posix(),
            "language": lang,
            "start_line": start + 1,
            "end_line": min(start + 25, len(lines)),
        })

if not chunks:
    raise SystemExit(f"No .py or .md chunks found under {args.path}")

# Step 2: Embed & index into Chroma
embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
client = chromadb.Client()
col = client.create_collection("repo_index", metadata={"hnsw:space": "cosine"})
col.add(
    ids=[c["id"] for c in chunks],
    documents=[c["text"] for c in chunks],
    embeddings=embedder.encode([c["text"] for c in chunks], normalize_embeddings=True).tolist(),
    metadatas=[{k: c[k] for k in ("file_path", "language", "start_line", "end_line")} for c in chunks],
)

# Step 3: Query with optional language filter + path_prefix filter
where = {"language": args.language} if args.language else None
q_vec = embedder.encode([args.query], normalize_embeddings=True).tolist()
res = col.query(query_embeddings=q_vec, n_results=max(args.k * 3, 10), where=where)
print(res)
hits = []
for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
    if args.path_prefix and not meta["file_path"].startswith(args.path_prefix):
        continue
    hits.append((dist, meta, doc))
    if len(hits) >= args.k:
        break

print(f"Indexed {len(chunks)} chunks from `{args.path}` | Query: '{args.query}'\n")
# print(hits)
for rank, (dist, meta, doc) in enumerate(hits, start=1):
    first_line = doc.splitlines()[0][:70]
    print(f"#{rank} dist={dist:.3f} | {meta['file_path']}:{meta['start_line']}-{meta['end_line']} | {first_line}")
