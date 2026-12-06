"""Topic 3 - Step 3: Validate-and-Retry Loop on Schema Errors.

What if the LLM produces valid JSON that breaks a Pydantic constraint
(e.g. `confidence` out of 0-1, or a missing citation)?
We feed the `ValidationError` back to the model and let it fix its mistake.

Run:
  python rag/code/topic_03/03_retry_on_error.py
"""

import sys
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_total_usage


class StrictAnswer(BaseModel):
    text: str = Field(min_length=5)
    citations: list[str] = Field(min_length=2)  # Force at least 2 citations!
    confidence: float = Field(ge=0.0, le=1.0)


MAX_RETRIES = 3

messages = [
    {
        "role": "system",
        "content": (
            "Return JSON with keys: `text` (string), `citations` (list of strings), "
            "and `confidence` (float between 0.0 and 1.0)."
        ),
    },
    {
        "role": "user",
        "content": (
            "Sources:\n"
            "- [handbook.md:4] Up to 7 PTO days roll over.\n"
            "- [handbook.md:5] Carryover requests are due before December 10.\n"
            "Question: Summarize the PTO carryover rule and cite both lines."
        ),
    },
]

results = []
for attempt in range(1, MAX_RETRIES + 1):
    res = chat_completion(
        messages,
        model="fast",
        temperature=1.0,
        # response_format={"type": "json_object"},
        use_cache=False,
    )  
    results.append(res)

    try:
        answer = StrictAnswer.model_validate_json(res.content)
        print(f"Succeeded on attempt {attempt}!")
        print(answer.model_dump_json(indent=2))
        break
    except ValidationError as err:
        print(f"Attempt {attempt} failed validation:\n{err}\n")
        # Append the failed reply + error so the model knows what to fix
        messages.append({"role": "assistant", "content": res.content})
        messages.append({
            "role": "user",
            "content": f"Your JSON failed validation with this error:\n{err}\nFix it and return valid JSON.",
        })
else:
    print("Gave up after MAX_RETRIES.")

print_total_usage(results)
