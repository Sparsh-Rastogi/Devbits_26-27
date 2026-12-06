# 3. Structured Outputs (Pydantic / JSON Mode)

In production RAG and agent pipelines, plain prose isn't enough. Your code needs predictable fields for **citations**, **evaluation scores**, **routing decisions**, and **tool arguments**.

---

## 1. Why Plain Prompting Breaks

Asking an LLM *"Please reply in JSON"* fails surprisingly often:
- It wraps JSON in markdown fences (` ```json ... ``` `) that crash `json.loads()`.
- It adds conversational filler (*"Here is your JSON:"*) before or after the object.
- It omits required keys, uses strings instead of numbers (`"0.85"`), or violates value ranges (`confidence = 1.5`).

---

## 2. Two Layers of Defense: JSON Mode + Pydantic

Reliable structured outputs combine two pieces:

| Layer | What It Guarantees | What It Does **Not** Guarantee |
| :--- | :--- | :--- |
| **Provider JSON Mode** (`response_format={"type": "json_object"}`) | Output is syntactically valid JSON (no prose or markdown wrappers) | Correct field names, types, or domain rules (`0 <= confidence <= 1`) |
| **Pydantic Schema** (`BaseModel`) | Exact field names, Python types, list constraints, and value bounds | That the LLM obeys the schema on the first try |

To close the last gap, wrap the call in a **validate-and-retry loop**:
1. Ask the LLM (with JSON mode + schema instructions).
2. Run `MyModel.model_validate_json(response.content)`.
3. If `ValidationError` is raised, append the error message to the conversation and ask the LLM to fix it.

---

## 3. Where Structured Outputs Are Used Next

- **Citations (Topic 8):** `CitedAnswer(answer: str, citations: list[str], is_answerable: bool)`
- **Query Routing (Topic 9 & Phase 2):** `SearchQueries(queries: list[str])`
- **LLM-as-a-Judge (Topic 12):** `TriadGrade(score: int, reason: str)`

---

## Demo: `rag/code/topic_03/`

Walk through the three progressive scripts:

1. **`01_plain_json_problem.py`** — Ask for JSON via plain text and watch `json.loads()` fail or need cleanup.
2. **`02_pydantic_validation.py`** — Combine Groq JSON mode with a Pydantic `Answer` model (`text`, `citations`, `confidence`).
3. **`03_retry_on_error.py`** — Feed Pydantic `ValidationError` messages back into a retry loop until validation passes.

### Run it

```bash
python rag/code/topic_03/01_plain_json_problem.py
python rag/code/topic_03/02_pydantic_validation.py
python rag/code/topic_03/03_retry_on_error.py
```

### Tweak

1. **In `01_plain_json_problem.py`:** Change `TEMPERATURE = 0.8` and re-run to see how often prose or markdown fences break `json.loads()`.
2. **In `02_pydantic_validation.py`:** Add a new field like `follow_up_question: str` or change `confidence` bounds (`ge=0.0, le=1.0`) in `Answer`.
3. **In `03_retry_on_error.py`:** Lower `MAX_RETRIES = 1` or tighten the validator (e.g., require at least 2 citations) to observe retries firing.

### Observe

- Plain prompting frequently adds markdown code fences or extra text even when told not to.
- `response_format={"type": "json_object"}` guarantees valid JSON syntax, while Pydantic catches missing keys or invalid ranges.
- Feeding `ValidationError` back to the model turns occasional schema mistakes into self-healing outputs.

### Try this

In `02_pydantic_validation.py`, change the prompt so it **doesn't** mention the exact field names (`text`, `citations`, `confidence`) while keeping JSON mode on. Notice that JSON mode still outputs valid JSON—but with guessed keys—which Pydantic immediately catches.
