"""Topic 5 - Step 2: Filter Out Junk Directories, Lockfiles & Big Files.

Shows why real repos MUST ignore `.git/`, `node_modules/`, `.venv/`, lockfiles,
and oversized generated files before indexing.

Run:
  python rag/code/topic_05/02_ignore_junk_files.py
  python rag/code/topic_05/02_ignore_junk_files.py --path .
"""

import argparse
from pathlib import Path

# --- SETTINGS (tweak these!) ---
IGNORE_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".cache", "chroma_db"} #try removing .venv   
IGNORE_FILES = {"package-lock.json", "poetry.lock", "yarn.lock", "uv.lock"}
ALLOWED_EXTS = {".md", ".py", ".txt", ".json", ".yaml", ".yml"}
MAX_FILE_KB = 100
# -------------------------------

parser = argparse.ArgumentParser(description="Compare unfiltered vs filtered corpus size.")
parser.add_argument("--path", default=".", help="Folder to scan (default: repo root '.').")
args = parser.parse_args()

root = Path(args.path)
all_files = [p for p in root.rglob("*") if p.is_file()]

kept = []
skipped = {"ignored_dir": 0, "bad_ext_or_lock": 0, "too_large": 0}

for path in all_files:
    if any(part in IGNORE_DIRS for part in path.parts):
        skipped["ignored_dir"] += 1
        continue
    if path.name in IGNORE_FILES or path.suffix.lower() not in ALLOWED_EXTS:
        skipped["bad_ext_or_lock"] += 1
        continue
    if path.stat().st_size > MAX_FILE_KB * 1024:
        skipped["too_large"] += 1
        continue
    kept.append(path)

print(f"Total files found in `{root}`: {len(all_files)}")
print(f"Skipped -> {skipped}")
print(f"Kept ({len(kept)} clean text/code files):")
for p in sorted(kept)[:15]:
    print(f"  + {p}")
if len(kept) > 15:
    print(f"  ... and {len(kept) - 15} more")
