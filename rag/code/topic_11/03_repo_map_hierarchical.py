"""Topic 11 - Step 3: Hierarchical Retrieval With a Repo Map.

Compares answering a repo-wide architecture question:
  - WITHOUT `--repo_map` (only top-3 local chunks)
  - WITH `--repo_map` (compact tree + 1-line file summaries prepended)

Run:
  python rag/code/topic_11/03_repo_map_hierarchical.py
  python rag/code/topic_11/03_repo_map_hierarchical.py --repo_map
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_usage

IGNORE_DIRS = {".git", ".venv", "__pycache__", ".cache", "node_modules", "chroma_db"}

parser = argparse.ArgumentParser(description="Compare Naive chunks vs Repo Map + chunks.")
parser.add_argument("--path", default="rag", help="Repository folder to map (default: rag).")
parser.add_argument("--question", default="How is this repository structured and where do demos live?")
parser.add_argument("--repo_map", action="store_true", help="Prepend a directory tree + 1-line file summaries.")
args = parser.parse_args()

chunks = []
map_lines = []
for p in sorted(Path(args.path).rglob("*")):
    if not p.is_file() or any(d in IGNORE_DIRS for d in p.parts):
        continue
    if p.suffix.lower() not in {".py", ".md", ".txt", ".html"}:
        continue

    text = p.read_text(encoding="utf-8", errors="ignore")
    first_nonempty = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")[:70]
    map_lines.append(f"- {p.as_posix()} : {first_nonempty}")

    # Take first 20 lines as a sample local chunk
    snippet = "\n".join(text.splitlines()[:20]).strip()
    if snippet:
        chunks.append(f"[{p.as_posix()}:1-20]\n{snippet}")

embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
doc_vecs = embedder.encode(chunks, normalize_embeddings=True)
q_vec = embedder.encode([args.question], normalize_embeddings=True)[0]
top_ids = np.argsort(np.dot(doc_vecs, q_vec))[::-1][:3]
top_chunks = "\n\n".join(chunks[i] for i in top_ids)

context = top_chunks
if args.repo_map:
    repo_map_text = "REPO MAP:\n" + "\n".join(map_lines[:40])
    print(repo_map_text + "\n")
    context = repo_map_text + "\n\nTOP CHUNKS:\n" + top_chunks

res = chat_completion(
    [
        {"role": "system", "content": "Answer concisely using ONLY the provided context."},
        {"role": "user", "content": f"{context}\n\nQuestion: {args.question}"},
    ],
    model="fast",
    temperature=0.0,
)

print(f"=== Answer (repo_map={'ON' if args.repo_map else 'OFF'}) ===")
print(res.content.strip())
print_usage(res)
