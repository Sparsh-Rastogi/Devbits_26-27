"""Topic 7 - Step 2: Metadata Filtering in ChromaDB.

Attaches `language` and `folder` metadata to every chunk so queries can
pre-filter out tests, docs, or unrelated languages.

Run:
  python rag/code/topic_07/02_metadata_filtering.py
"""

import chromadb
from sentence_transformers import SentenceTransformer

CHUNKS = [
    {"text": "def verify_jwt(token): checks signature and expiry.", "language": "python", "folder": "src/auth"},
    {"text": "def test_verify_jwt_expired(): asserts 401 status.", "language": "python", "folder": "tests"},
    {"text": "Auth Middleware docs: JWT tokens expire after 15 minutes.", "language": "markdown", "folder": "docs"},
    {"text": "export function parseJwt(token) { return atob(token.split('.')[1]); }", "language": "javascript", "folder": "web/auth"},
]

embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
client = chromadb.Client()
col = client.create_collection("filtered_demo", metadata={"hnsw:space": "cosine"})

col.add(
    ids=[f"id_{i}" for i in range(len(CHUNKS))],
    documents=[c["text"] for c in CHUNKS],
    embeddings=embedder.encode([c["text"] for c in CHUNKS], normalize_embeddings=True).tolist(),
    metadatas=[{"language": c["language"], "folder": c["folder"]} for c in CHUNKS],
)

query = "JWT token expiration"
q_vec = embedder.encode([query], normalize_embeddings=True).tolist()

FILTERS = [
    ("No filter", None),
    ("Only Python", {"language": "python"}),
    ("Python inside src/auth", {"$and": [{"language": "python"}, {"folder": "src/auth"}]}),
    ("Too strict (language='rust')", {"language": "rust"}),
]

for label, where_filter in FILTERS:
    res = col.query(query_embeddings=q_vec, n_results=3, where=where_filter)
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    # print(res["metadatas"])
    print(f"\n=== {label} ===")
    if not docs:
        print("  (0 results — filter matched nothing)")
    for d, m in zip(docs, metas):
        print(f"  [{m['language']} | {m['folder']}] {d}")
