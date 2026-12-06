"""Topic 5 - Step 1: Load Markdown and Python Files From a Folder.

Walks a folder (defaults to `rag/`) and prints simple stats per file.

Run:
  python rag/code/topic_05/01_load_markdown_and_code.py
  python rag/code/topic_05/01_load_markdown_and_code.py --path rag/theory
"""

import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description="Load .md and .py files from a folder.")
parser.add_argument("--path", default="rag", help="Folder to scan (default: rag).")
args = parser.parse_args()

root = Path(args.path)
ALLOWED_EXTS = {".md", ".py"}

docs = []
for file_path in sorted(root.rglob("*")):
    if not file_path.is_file() or file_path.suffix not in ALLOWED_EXTS:
        continue

    text = file_path.read_text(encoding="utf-8", errors="ignore")
    docs.append({"path": str(file_path), "chars": len(text), "lines": len(text.splitlines())})

print(f"Scanned `{root}` -> loaded {len(docs)} file(s):\n")
for doc in docs:
    print(f"  {doc['path']:<55} | {doc['lines']:>4} lines | {doc['chars']:>6} chars")
