"""Topic 1 - Step 2: Temperature, Top-P, and Token Limits.

Change the numbers in the SETTINGS block below and re-run to see:
  - How temperature controls randomness across multiple runs
  - What happens when max_tokens cuts a reply off early (finish_reason='length')

Run:
  python rag/code/topic_01/02_temperature_and_tokens.py
"""

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = os.getenv("GROQ_MODEL_FAST", "qwen/qwen3.8-27b")

# --- SETTINGS (tweak one at a time and re-run!) ---
TEMPERATURE = 1.5   # Try: 0.0 (repeatable), 0.7 (balanced), 1.5 (very random)
TOP_P = 1.0         # Try: 0.5 vs 1.0 (usually keep 1.0 when tuning temperature)
MAX_TOKENS = 60     # Try: 15 (truncates mid-sentence!) vs 300 (plenty of room)
N_RUNS = 3          # Number of times to repeat the same prompt
# --------------------------------------------------

PROMPT = "What is love?"

for run in range(1, N_RUNS + 1):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT}],
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_TOKENS,
    )

    choice = response.choices[0]
    usage = response.usage

    print(f"\n--- Run {run}/{N_RUNS} ---")
    print(choice.message.content)
    print(
        f"[finish_reason={choice.finish_reason} | "
        f"tokens: prompt={usage.prompt_tokens}, reply={usage.completion_tokens}]"
    )
