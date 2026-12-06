"""Topic 8 - Step 3: Baseline Naive RAG CLI Over Any Folder.

Indexes `.py` and `.md` files under `--path` (default: `rag/theory`), then answers
questions with inline `[file_path:start-end]` citations.

Run one question:
  python rag/code/topic_08/03_naive_rag_cli.py --question "When does finish_reason become length?" --show_context

Or interactive mode:
  python rag/code/topic_08/03_naive_rag_cli.py --path rag/code --show_context
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_usage

IGNORE_DIRS = {".git", ".venv", "__pycache__", ".cache", "node_modules", "chroma_db"}

parser = argparse.ArgumentParser(description="Interactive Naive RAG baseline CLI.")
parser.add_argument("--path", default="rag/theory", help="Folder to index (default: rag/theory).")
parser.add_argument("--k", type=int, default=3, help="Top-k chunks to retrieve (default: 3).")
parser.add_argument("--chunk_lines", type=int, default=30, help="Lines per chunk (default: 30).")
parser.add_argument("--temperature", type=float, default=0.0, help="LLM temperature (default: 0.0).")
parser.add_argument("--show_context", action="store_true", help="Print retrieved chunks before answering.")
parser.add_argument("--question", default=None, help="Ask a single question and exit.")
args = parser.parse_args()

# Step 1: Load and chunk files
chunks = []
for p in sorted(Path(args.path).rglob("*")):
    if not p.is_file() or any(d in IGNORE_DIRS for d in p.parts):
        continue
    if p.suffix.lower() not in {".py", ".md", ".txt"}:
        continue
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    for start in range(0, len(lines), args.chunk_lines):
        block = "\n".join(lines[start : start + args.chunk_lines]).strip()
        if block:
            tag = f"[{p.as_posix()}:{start + 1}-{min(start + args.chunk_lines, len(lines))}]"
            chunks.append(f"{tag}\n{block}")

if not chunks:
    raise SystemExit(f"No chunks found in {args.path}")

print(f"Indexed {len(chunks)} chunks from `{args.path}`. Loading embedder...")
embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
chunk_vecs = embedder.encode(chunks, normalize_embeddings=True)

SYSTEM_PROMPT = (
    "Answer the question using ONLY the provided chunks.\n"
    "Cite sources inline using their exact bracketed tag like [path:1-30].\n"
    "If the chunks do not answer the question, say 'I don't know based on the indexed files.'"
)


def answer_question(question: str) -> None:
    q_vec = embedder.encode([question], normalize_embeddings=True)[0]
    scores = np.dot(chunk_vecs, q_vec)
    top_ids = np.argsort(scores)[::-1][: args.k]
    retrieved = [chunks[i] for i in top_ids]

    if args.show_context:
        print("\n--- Retrieved Context ---")
        for rank, c in enumerate(retrieved, start=1):
            print(f"\n(#{rank} score={scores[top_ids[rank - 1]]:.3f})\n{c[:300]}...")

    res = chat_completion(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Context:\n" + "\n\n".join(retrieved) + f"\n\nQuestion: {question}"},
        ],
        model="fast",
        temperature=args.temperature,
    )
    print("\n--- Answer ---")
    print(res.content.strip())
    print_usage(res)


if args.question:
    answer_question(args.question)
else:
    print("Interactive Naive RAG ready. Type 'exit' to quit.")
    while True:
        q = input("\nAsk> ").strip()
        if not q or q.lower() in {"exit", "quit"}:
            break
        answer_question(q)
