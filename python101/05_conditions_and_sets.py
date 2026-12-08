# Conditions (if / elif / else) & Sets (unique items, fast lookup)
# Python uses indentation (4 spaces) instead of `{}` — no curly braces needed!

attendance = 76

if attendance >= 75:
    print("Safe! No prof drama.")
elif attendance >= 60:
    print("Danger zone... start attending 8am lectures.")
else:
    print("Cooked.")


# `and`, `or`, `not`, `in` read almost like English
files = ["notes.md", "rag.py", "memes.png", "secrets.env"]
allowed_exts = {".md", ".py"}  # set: like C++ unordered_set, super fast `in` check!

for f in files:
    if not (f.endswith(".md") or f.endswith(".py")):
        continue  # skip anything else
    print("Loading:", f)


# Set also kills duplicates automatically (used in RAG context packing!)
chunks = ["intro", "api", "intro", "cache", "api"]
seen = set()
unique = []

for c in chunks:
    if c not in seen:
        seen.add(c)
        unique.append(c)

print("Unique chunks (in order):", unique)

# One-line if/else (ternary in C++ -> `x ? a : b`)
cached = True
status = "CACHE" if cached else "LIVE"
print("Status:", status)

# Try changing `attendance` or adding ".txt" to `allowed_exts`!
