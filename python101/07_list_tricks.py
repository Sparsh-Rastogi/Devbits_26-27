# List tricks you WILL see in RAG (slicing, enumerate, zip, comprehensions, lambda)

nums = [10, 20, 30, 40, 50]

# 1. Slicing: list[start:stop] and list[::-1] to reverse
print("First 2:", nums[:2])
print("Last 2:", nums[-2:])
print("Reversed top 3:", nums[::-1][:3])  # RAG uses `np.argsort(scores)[::-1][:TOP_K]`!


# 2. `enumerate` gives index + item; `zip` loops two lists side-by-side
docs = ["auth.py", "retry.py", "cache.py"]
scores = [0.41, 0.92, 0.78]

for rank, doc in enumerate(docs, start=1):
    print(f"#{rank}: {doc}")

for doc, s in zip(docs, scores):
    print(f"{doc} -> {s}")


# 3. List & dict comprehensions (a compact 1-line `for` loop inside [] or {})
# Normal loop way:  upper_docs = [] ... for d in docs: upper_docs.append(d.upper())
# Comprehension way:
upper_docs = [d.upper() for d in docs]
score_map = {doc: s for doc, s in zip(docs, scores)}
print("Upper:", upper_docs)
print("Score map:", score_map)


# 4. Sorting with `lambda` (a tiny throwaway 1-line function)
# Here `x` is each `(doc, score)` pair, and `x[1]` says "sort by the score, not the name"
ranked = sorted(score_map.items(), key=lambda x: x[1], reverse=True)
print("Ranked best->worst:", ranked)

# Try filtering `score_map` with a comprehension: [d for d, s in score_map.items() if s > 0.5]
