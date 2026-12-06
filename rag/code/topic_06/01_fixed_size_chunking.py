"""Topic 6 - Step 1: Fixed-Size Chunking (and Why It Cuts Functions in Half).

Splits a sample Python file every `CHUNK_SIZE` characters with `OVERLAP`.

Run:
  python rag/code/topic_06/01_fixed_size_chunking.py
"""

# --- SETTINGS (tweak these!) ---
CHUNK_SIZE = 160  # Try 160, 300, 500
OVERLAP = 30      # Try 0 vs 40 to see duplicated boundary text
# -------------------------------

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

step = CHUNK_SIZE - OVERLAP
chunks = []
for start in range(0, len(SAMPLE_CODE), step):
    chunk = SAMPLE_CODE[start : start + CHUNK_SIZE]
    chunks.append((start, start + len(chunk), chunk))

print(f"Chunk size={CHUNK_SIZE}, overlap={OVERLAP} -> {len(chunks)} chunks\n")
for idx, (s, e, text) in enumerate(chunks, start=1):
    print(f"--- Chunk {idx} (chars {s}-{e}) ---")
    print(text)
