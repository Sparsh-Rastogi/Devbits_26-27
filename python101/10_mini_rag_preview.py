# Mini RAG Preview (no API key needed!)
# If you can read this file comfortably, you are ready for `rag/code/`!

TOP_K = 2
QUESTION = "where can I get samosa and chai?"

CHUNKS = [
    "[canteen.md] LC serves hot samosa and chai every evening at 5pm.",
    "[wifi.md] Hostel Wi-Fi resets at 2am; reconnect to eduroam if it drops.",
    "[rag.md] RAG retrieves relevant chunks first, then feeds them to the LLM.",
    "[exam.md] Minimum 75% attendance is required before midsems.",
]

def tokenize(text: str) -> set[str]:
    return set(text.lower().replace("?", "").split())

def retrieve(query: str, chunks: list[str], k: int = 2) -> list[tuple[int, str]]:
    q_words = tokenize(query)
    scored = []
    for chunk in chunks:
        overlap = len(q_words & tokenize(chunk))  # `&` = set intersection (shared words)
        scored.append((overlap, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]

# Step 1: Retrieve top-k chunks
top_chunks = retrieve(QUESTION, CHUNKS, k=TOP_K)
print("Retrieved:")
for score, text in top_chunks:
    print(f"  (matches={score}) {text}")

# Step 2: Build the prompt just like `rag/code/topic_08/01_basic_rag.py`
context = "\n".join(text for _, text in top_chunks)
messages = [
    {"role": "system", "content": "Answer using ONLY the context below."},
    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {QUESTION}"},
]

print("\nPrompt ready to send to Groq:")
print(messages[1]["content"])

# Next stop -> try running `python rag/code/topic_01/01_first_call.py`!
