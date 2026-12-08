# Paths, reading files, JSON, and .env secrets (no more hardcoded file paths!)

import json
import os
from pathlib import Path

# 1. `Path` handles `/` cleanly on Windows, Mac, and Linux
folder = Path("python101")
first_file = folder / "01_loop.py"  # `/` joins paths!

if first_file.exists():
    text = first_file.read_text(encoding="utf-8")
    print(f"{first_file} has {len(text.splitlines())} lines")

# Find all .py files in a folder
py_files = sorted(folder.glob("*.py"))
print("Files found:", [p.name for p in py_files])


# 2. JSON <-> Python dict (LLMs love replying in JSON!)
# `dumps` = dict -> JSON string, `loads` = JSON string -> dict
payload = {"model": "fast", "temperature": 0.2, "tags": ["rag", "python"]}
json_text = json.dumps(payload, indent=2)
print("\nAs JSON string:\n" + json_text)

parsed = json.loads(json_text)
print("Model back as dict value:", parsed["model"])


# 3. Environment variables (`os.getenv`)
# In RAG, `load_dotenv()` loads your `.env` file, then `os.getenv` reads the secret safely
api_key = os.getenv("GROQ_API_KEY", "not-set-yet")
print("\nGROQ_API_KEY:", "loaded!" if api_key != "not-set-yet" else "not set in shell (that's fine here)")

# Try changing `folder.glob("*.py")` to `Path("rag/code").rglob("*.py")` to see all RAG demos!
