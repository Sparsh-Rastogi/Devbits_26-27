# Strings & f-strings (you'll see f"..." in literally every RAG file)

topic = "RAG"
score = 0.8765

# Put `f` before quotes and drop variables inside `{}`
print(f"Learning {topic}! Confidence: {score:.2f}")  # `.2f` = 2 decimal places


# Triple quotes `"""..."""` let you write multi-line strings (great for LLM prompts)
prompt = f"""You are a helpful tutor.
Topic: {topic}
Keep it under 2 lines."""
print(prompt)


# Useful string methods you'll see when cleaning text & LLM replies
raw = "   Hello World!   \n"
clean = raw.strip().lower()  # strip() removes outer spaces/newlines; lower() = lowercase
print("Cleaned:", repr(clean))

words = "bm25 vs dense search".split()  # splits on spaces into a list
print("Words:", words)


# `"\n".join(list)` glues a list of strings back together (used to pack chunks into a prompt!)
chunks = [
    "[auth.py] checks JWT token",
    "[retry.py] sleeps on HTTP 429",
]
context = "\n".join(chunks)
print("\nContext sent to LLM:\n" + context)

# Try joining `words` with `" -> "` instead of `"\n"`!
