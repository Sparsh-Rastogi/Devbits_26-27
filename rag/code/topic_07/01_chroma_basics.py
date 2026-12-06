"""Topic 7 - Step 1: Storing and Querying Embeddings in ChromaDB.

Creates an in-memory Chroma collection, embeds 6 short chunks locally,
and runs a semantic search query.

Run:
  python rag/code/topic_07/01_chroma_basics.py
"""

import chromadb
from sentence_transformers import SentenceTransformer

TOP_K = 3
QUERY = "how do we validate JWT tokens?"

DOCS = [
    "def verify_jwt(token): checks signature and expiration timestamp.",
    "def hash_password(pw): uses bcrypt with 12 salt rounds.",
    "PostgreSQL connection pool uses min_size=2 and max_size=10.",
    "Frontend login form sends email and password to /api/login.",
    "Rate limiter allows 30 requests per minute per API key.",
    "Unit tests for JWT expiration live in tests/test_auth.py.",
]

# Step 1: Embed documents locally
embedder = SentenceTransformer("all-MiniLM-L6-v2", token=False)
embeddings = embedder.encode(DOCS, normalize_embeddings=True).tolist()

# Step 2: Store in an in-memory Chroma collection
client = chromadb.Client()
collection = client.create_collection(
    name="demo_chunks",
    metadata={"hnsw:space": "cosine"},
)
collection.add(
    ids=[f"doc_{i}" for i in range(len(DOCS))],
    documents=DOCS,
    embeddings=embeddings,
)

# Step 3: Embed the query and search top-k
q_vec = embedder.encode([QUERY], normalize_embeddings=True).tolist()
results = collection.query(query_embeddings=q_vec, n_results=TOP_K)

print(f"Query: {QUERY} (top {TOP_K})\n")
for doc, dist in zip(results["documents"][0], results["distances"][0]):
    print(f"  dist={dist:.3f} | {doc}")
