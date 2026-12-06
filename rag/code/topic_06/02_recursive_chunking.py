"""Topic 6 - Step 2: Recursive Separator Chunking + Line Numbers.

Splits text using a priority list of separators (`\nclass `, `\ndef `, `\n\n`, `\n`)
so chunks break on logical boundaries whenever possible, and tracks `start_line` / `end_line`.

Run:
  python rag/code/topic_06/02_recursive_chunking.py
"""

# --- SETTINGS ---
MAX_CHUNK_CHARS = 240
SEPARATORS = ["\nclass ", "\ndef ", "\n\n", "\n", " "]
# ----------------

SAMPLE_CODE = '''\
class AuthService:
    """Handles token validation and user lookup."""

    def verify_token(self, token: str) -> bool:
        if not token.startswith("nst_"):
            return False
        return len(token) == 32

    def get_user_role(self, user_id: int) -> str:
        roles = {1: "admin", 2: "editor"}
        return roles.get(user_id, "viewer")


def format_audit_log(user_id: int, action: str) -> str:
    return f"[AUDIT] user={user_id} action={action}"
'''


def recursive_split(text, max_chars, seps):
    if len(text) <= max_chars or not seps:
        return [text]

    sep = seps[0]
    if sep not in text:
        return recursive_split(text, max_chars, seps[1:])

    pieces = text.split(sep)
    chunks, current = [], pieces[0]
    for piece in pieces[1:]:
        candidate = current + sep + piece
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.extend(recursive_split(current, max_chars, seps[1:]))
            current = sep.lstrip("\n") + piece if sep.startswith("\n") else piece
    if current:
        chunks.extend(recursive_split(current, max_chars, seps[1:]))
    return [c.strip("\n") for c in chunks if c.strip()]


chunks = recursive_split(SAMPLE_CODE, MAX_CHUNK_CHARS, SEPARATORS)
cursor = 0
print(f"Recursive split (max_chars={MAX_CHUNK_CHARS}) -> {len(chunks)} chunks\n")
for idx, chunk in enumerate(chunks, start=1):
    pos = SAMPLE_CODE.find(chunk, cursor)
    start_line = SAMPLE_CODE[:pos].count("\n") + 1
    end_line = start_line + chunk.count("\n")
    cursor = pos + len(chunk)
    print(f"--- Chunk {idx} (lines {start_line}-{end_line}, {len(chunk)} chars) ---")
    print(chunk)
