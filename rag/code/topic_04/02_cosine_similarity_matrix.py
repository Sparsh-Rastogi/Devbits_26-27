"""Topic 4 - Step 2: Pairwise Cosine Similarity Matrix.

Embeds 6 short texts (paraphrases, negation, Python code, unrelated topic)
and prints a similarity grid from -1.0 to 1.0.

Run:
  python rag/code/topic_04/02_cosine_similarity_matrix.py
"""

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME, token=False)

ITEMS = [
    ("paraphrase_a", "The cache allows concurrent reads safely."),
    ("paraphrase_b", "Multiple threads can read the cache at once."),
    ("negation",     "The cache is NOT thread-safe for concurrent reads."),
    ("code_snippet", "def retry_backoff(attempt): return 2 ** attempt"),
    ("code_doc",     "Calculate exponential wait delay for retry attempts."),
    ("unrelated",    "Bake sourdough bread at 450 degrees for 30 minutes."),
]

labels = [label for label, _ in ITEMS]
texts = [text for _, text in ITEMS]

# Normalized vectors -> cosine similarity is just matrix multiply (V @ V.T)
vectors = model.encode(texts, normalize_embeddings=True)
sim_matrix = np.matmul(vectors, vectors.T)

print(f"{'':<13} " + " ".join(f"{lbl[:10]:>10}" for lbl in labels))
print("-" * (14 + 11 * len(labels)))
for i, lbl in enumerate(labels):
    row = " ".join(f"{sim_matrix[i][j]:>10.2f}" for j in range(len(labels)))
    print(f"{lbl:<13} {row}")

print("\nNotice how 'negation' still scores very high against 'paraphrase_a'!")
