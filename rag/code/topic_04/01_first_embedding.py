"""Topic 4 - Step 1: What an Embedding Actually Looks Like.

Loads a small local embedding model (`all-MiniLM-L6-v2`) and turns text
into a list of 384 floating-point numbers.

Run:
  python rag/code/topic_04/01_first_embedding.py
"""

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"  # Try "BAAI/bge-small-en-v1.5" too

print(f"Loading local embedding model: {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME, token=False)

sentences = [
    "How do I reset my account password?",
    "Steps for rotating user login credentials.",
]

# Convert text -> numpy array of shape (num_sentences, embedding_dim)
vectors = model.encode(sentences, normalize_embeddings=True)

print("Vector matrix shape:", vectors.shape)
for text, vec in zip(sentences, vectors):
    preview = ", ".join(f"{x:.4f}" for x in vec[:6])
    print(f"\nText: {text}")
    print(f"First 6 of {len(vec)} numbers: [{preview}, ...]")
