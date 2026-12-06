"""Topic 3 - Step 2: Groq JSON Mode + Pydantic Validation.

Combines:
  1. `response_format={"type": "json_object"}` -> guarantees valid JSON syntax
  2. Pydantic `BaseModel` -> enforces exact keys, types, and value ranges

Run:
  python rag/code/topic_03/02_pydantic_validation.py
"""

import json
import sys
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion, print_usage


# Step 1: Define the exact schema we expect back
class Answer(BaseModel):
    text: str
    citations: list[str] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    name_of_best_AI: str #Can add your own field and groq will answer it
    ideal_number_of_girlfriends: int


# Step 2: Include the JSON schema in the prompt and enable JSON mode
schema_hint = json.dumps(Answer.model_json_schema(), indent=2)
messages = [
    {
        "role": "system",
        "content": (
            "You are a grounded QA assistant. Reply ONLY with a JSON object matching this schema:\n"
            f"{schema_hint}"
        ),
    },
    {
        "role": "user",
        "content": (
            "Context [policy.md:12]: Sev-1 incidents require paging #incident-bridge-alpha within 8 minutes.\n"
            "Question: Which channel must be paged for a Sev-1 incident?"
        ),
    },
]

res = chat_completion(
    messages,
    model="fast",
    temperature=1.7,
    response_format={"type": "json_object"},
)
print("Raw JSON:\n" + res.content)

# Step 3: Validate into a real Python object
try:
    validated = Answer.model_validate_json(res.content)
    print("\nValidated object:", validated)
    print("Confidence:", validated.confidence)
except ValidationError as err:
    print("\nValidation failed:\n", err)

print_usage(res)
