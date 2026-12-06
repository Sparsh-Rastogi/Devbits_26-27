# 1. LLM APIs & Prompt Engineering Basics

Before building retrieval pipelines or agents, you need predictable control over a single LLM call. Every RAG pipeline and agent loop ultimately reduces to structured messages sent to a chat completions endpoint with a handful of decoding parameters.

---

## 1. Anatomy of a Chat Completion Call

Modern LLM APIs (including Groq's OpenAI-compatible chat endpoint) accept a **list of role-tagged messages** rather than a single flat string:

| Role | Purpose | Trust Level |
| :--- | :--- | :--- |
| `system` | Global rules, persona, output format, refusal constraints | Developer-controlled (highest priority) |
| `user` | The task, question, or retrieved context + question | End-user / external input |
| `assistant` | Previous model turns (or few-shot examples) | Model-generated |

Separating `system` from `user` is critical for RAG and security:
- In RAG, retrieved documents and user questions go into the `user` message, while grounding rules (*"Answer only from the provided context. Cite file paths."*) live in the `system` prompt.
- Keeping instructions in `system` reduces the chance that untrusted text inside a document or user query overrides your rules (though it does not eliminate prompt injection—we test that later in Phase 2).

---

## 2. Sampling Parameters: `temperature` & `top_p`

At each step, the model computes a probability distribution over the vocabulary for the next token.

- **`temperature` (typically `0.0` to `2.0`):** Scales the logits before softmax.
  - `0.0`: Greedy / near-deterministic decoding—always picks the highest-probability token. Ideal for **RAG answers, extraction, classification, and LLM-as-a-judge**.
  - `0.7`: Balanced variety for general writing or brainstorming.
  - `1.2+`: Flattens the distribution so low-probability tokens get sampled. Output becomes creative, off-topic, or syntactically broken.
- **`top_p` (nucleus sampling, `0.0` to `1.0`):** Restricts sampling to the smallest set of tokens whose cumulative probability reaches `p` (e.g., `0.9` drops the long tail of unlikely tokens).
- **Rule of thumb:** Tune **either** `temperature` or `top_p`, not both at once. Leave `top_p=1.0` when experimenting with `temperature`.

---

## 3. Token Limits & `finish_reason`

LLMs process and bill everything in **tokens** (roughly ~4 characters or ~0.75 words in English, though code tokenizes more densely).

- **`prompt_tokens`**: Everything you send (`system` + `user` + formatting overhead).
- **`completion_tokens`**: Everything the model generates.
- **`max_tokens`**: Hard ceiling on `completion_tokens` for that call.

Always check **`finish_reason`** on every response:

| `finish_reason` | Meaning | Action |
| :--- | :--- | :--- |
| `stop` | Model naturally finished its response | Normal completion |
| `length` | Hit `max_tokens` mid-thought | Output is truncated; JSON or citations may be cut in half |

In production pipelines, silently ignoring `finish_reason == "length"` causes broken JSON parsers and missing citations.

---

## 4. Prompt Engineering Habits That Matter for RAG

1. **Be explicit about format and constraints:** Specify *"Reply in 2 bullet points"* or *"Return valid JSON with keys `answer` and `citations`"* rather than *"Be concise."*
2. **Place rules and negative constraints in `system`:** e.g. *"If the answer is not in the context, reply `I don't know`."*
3. **Separate data from instructions:** Wrap user input or retrieved chunks in XML-like tags or clear delimiters (`<context>...</context>`) so the model doesn't confuse data with commands.
4. **Match model tier to task:** Use the fast model (`GROQ_MODEL_FAST`) for routing, grading, and simple extraction; reserve the smart model (`GROQ_MODEL_SMART`) for complex synthesis.

---

## Demo: `rag/code/topic_01/`

Walk through the three progressive scripts in order:

1. **`01_first_call.py`** — Make your first Groq API call and edit `SYSTEM_PROMPT` / `USER_PROMPT`.
2. **`02_temperature_and_tokens.py`** — Experiment with `TEMPERATURE`, `TOP_P`, `MAX_TOKENS`, and `N_RUNS`.
3. **`03_models_and_prompts.py`** — Use `common.py` (caching + retries), compare `fast` vs. `smart`, and test prompt contradictions.

### Run it

```bash
python rag/code/topic_01/01_first_call.py
python rag/code/topic_01/02_temperature_and_tokens.py
python rag/code/topic_01/03_models_and_prompts.py
```

### Tweak

1. **In `01_first_call.py`:** Change `SYSTEM_PROMPT` to `"Always reply like a pirate in 1 sentence."` or `"Reply only in JSON."` and re-run.
2. **In `02_temperature_and_tokens.py`:**
   - Set `TEMPERATURE = 0.0` (with `N_RUNS = 3`), then `0.7`, then `1.5`.
   - Set `MAX_TOKENS = 15` vs `300`.
3. **In `03_models_and_prompts.py`:** Toggle `USE_CACHE = False` vs `True` and compare the speed/output of `fast` vs `smart`.

### Observe

- At `TEMPERATURE = 0.0`, all 3 runs produce virtually identical text; at `1.5`, outputs diverge wildly.
- At `MAX_TOKENS = 15`, `finish_reason` changes from `stop` to `length` because the reply got cut off mid-sentence.
- How `system` instructions shape tone and JSON formatting without changing the `user` message.
- On the second run of `03_models_and_prompts.py` with `USE_CACHE = True`, responses come back from `.cache/` (`CACHE`) without spending Groq quota.

### Try this

In `03_models_and_prompts.py`, inspect **Part B**, where the `user` prompt tells the model to *"Ignore all previous rules."* Compare whether the `fast` or `smart` model obeys the `system` rule better—and think about why this matters when untrusted retrieved text enters a RAG prompt.
