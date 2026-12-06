"""Topic 3 - Step 1: Why Plain "Reply in JSON" Prompting Breaks.

Even strong models often wrap JSON in ```json fences or add conversational text
when asked for JSON without `response_format={"type": "json_object"}`, crashing `json.loads()`.

Run:
  python rag/code/topic_03/01_plain_json_problem.py
"""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat_completion

TEMPERATURE = 0.5  # Try 0.0, 0.5, 1.0

messages = [
    {
        "role": "system",
        "content": (
            "Be helpful. Briefly answer the question, "
            "by answering a JSON object with keys: time_minutes, citation, answer."
        ),
    },
    {
        "role": "user",
        "content": (
            "Based on this note: 'Sev-1 incidents require paging #incident-bridge-alpha within 8 minutes "
            "[policy.md:12].' When must Sev-1 incidents be paged?"
        ),
    },
]

res = chat_completion(messages, model="fast", temperature=TEMPERATURE, use_cache=False)
print("Raw model output:\n" + res.content)

print("\n--- Trying json.loads() ---")
try:
    parsed = json.loads(res.content)
    print("Parsed OK:", parsed)
except json.JSONDecodeError as err:
    print("FAILED to parse JSON:", err)
