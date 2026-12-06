# 2. Why RAG Exists

An LLM out of the box is a static snapshot of its training corpus. The moment your task involves **private data** (internal docs, your codebase), **recent events** (anything after the knowledge cutoff), or **verifiable facts** (citations back to source lines), parametric memory alone breaks down.

---

## 1. Two Fundamental Failure Modes of Standalone LLMs

1. **Knowledge Cutoff:** A model trained up to a fixed date cannot know about a library released last month, a PR merged yesterday, or an internal company policy that was never on the public internet.
2. **Hallucinations:** LLMs are trained to produce fluent, plausible continuations—not to say *"I don't have access to that."* When asked about an unknown internal rule or nonexistent API, a model will frequently invent confident-sounding numbers, URLs, or function names.

---

## 2. Three Ways to Give an LLM External Knowledge

When a model lacks the facts it needs, you have three architectural choices:

| Approach | How It Works | Strengths | Weaknesses |
| :--- | :--- | :--- | :--- |
| **Long-Context Prompting** | Stuff the entire document or codebase into the prompt | Zero indexing infrastructure; simple for small docs | Token cost and latency scale linearly; rate limits hit fast; attention degrades on buried facts (*"lost in the middle"*) |
| **Fine-Tuning** | Update model weights on your domain data | Adapts tone, style, and specialized formats | Expensive to re-run as data changes; does not reliably memorize exact facts or prevent hallucinations; no built-in citations |
| **RAG (Retrieval-Augmented Generation)** | Retrieve only the relevant chunks at query time and inject them into the prompt | Fresh data without retraining; orders-of-magnitude fewer tokens; natural source citations; per-user access control | Answer quality depends on retrieval quality (garbage in -> garbage out) |

### When to Choose Which?

- **Long-context prompting** works well when your entire knowledge base is small (a single 2–5 page spec) and queried infrequently.
- **Fine-tuning** teaches the model **how to speak or behave** (style, domain jargon, tool-use formatting), not **what the latest facts are**.
- **RAG** teaches the model **what the facts are right now**—and lets you verify every claim against retrieved chunks.

In practice, teams combine them: a general-purpose model + **RAG** for grounded, up-to-date facts, with optional fine-tuning only when behavioral adaptation is needed.

---

## 3. Why "Just Stuff Everything in Context" Still Fails

Even as context windows grow to 100k+ tokens, stuffing everything into every request has three hard costs:

1. **Cost & Quota:** Sending 20,000 tokens per question instead of 300 tokens burns ~65x more input tokens (and on free tiers like Groq, exhausts tokens-per-minute limits almost immediately).
2. **Latency:** Time-to-first-token increases with prompt length.
3. **Distraction ("Lost in the Middle"):** Irrelevant surrounding sections compete for attention, causing accuracy to drop—especially on smaller, faster models.

RAG solves all three by doing **cheap retrieval first** so the LLM only reads the relevant 1–3% of the corpus.

---

## Demo: `rag/code/topic_02/`

Walk through the three progressive scripts in order:

1. **`01_hallucination_without_context.py`** — Ask two questions with **no context**: a private company policy (refusal / wrong generic guesses) and a plausible-sounding fake technical feature (confident hallucination).
2. **`02_full_doc_vs_snippet.py`** — Compare stuffing the **entire policy** vs. injecting **only the relevant snippet**.
3. **`03_long_context_problem.py`** — Pad the document with `PAD_REPEATS` irrelevant paragraphs to see prompt tokens explode and accuracy degrade when facts are buried in the middle.

### Run it

```bash
python rag/code/topic_02/01_hallucination_without_context.py
python rag/code/topic_02/02_full_doc_vs_snippet.py
python rag/code/topic_02/03_long_context_problem.py
```

### Tweak

1. **In `01_hallucination_without_context.py`:** Add `"If you are not 100% sure, say 'I don't know.'"` to `SYSTEM_PROMPT` and see if it stops hallucinating on Test 2.
2. **In `02_full_doc_vs_snippet.py`:** Change `relevant_snippet = POLICY_SECTIONS["pto"]` to `POLICY_SECTIONS["hardware"]` to simulate a bad retriever returning the wrong chunk.
3. **In `03_long_context_problem.py`:** Increase `PAD_REPEATS` from `0` -> `15` -> `40`, and switch `MODEL` between `"fast"` and `"smart"`.

### Observe

- **Step 1 (No Context):** On Test 1, the model cannot retrieve internal facts (it either refuses or guesses wrong defaults like Dec 31); on Test 2, it confidently invents fake ports, config keys, and env vars for a feature that doesn't exist.
- **Step 2 (Full vs. Snippet):** Both answer accurately, but **Snippet Only** uses noticeably fewer `prompt_tokens`.
- **Step 3 (Padded Long Context):** As `PAD_REPEATS` increases, `prompt_tokens` and latency jump while **Snippet Only** stays tiny, fast, and accurate.

### Try this

In `02_full_doc_vs_snippet.py`, set `QUESTION = "Does Northstar reimburse dental braces?"` and observe how `"Answer using ONLY the policy text below..."` prevents hallucination by returning `"I don't know."`
