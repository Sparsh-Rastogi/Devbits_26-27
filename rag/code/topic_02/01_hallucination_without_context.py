"""Topic 2 - Step 1: Why Standalone LLMs Fail Without Context.

Without RAG, an LLM fails in two ways:
  1. Private data -> refuses (or guesses generic wrong defaults)
  2. Obscure/fake technical detail -> confidently hallucinates specs that don't exist

Try adding "If you are not 100% sure, say 'I don't know.'" to `SYSTEM_PROMPT`!

Run:
  python rag/code/topic_02/01_hallucination_without_context.py
"""

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = os.getenv("GROQ_MODEL_FAST", "qwen/qwen3.8-27b")

SYSTEM_PROMPT = "You are a helpful software engineering & company assistant. Answer directly and concisely."

# See the change in hallucination by uncommenting below system prompt
# SYSTEM_PROMPT = "You are a helpful software engineering & company assistant. Answer only what you know for sure"

TESTS = [
    # (
    #     "1. Private Company Policy (actual answer: 7 days, Dec 10, NSTAR-SAB-4)",
    #     "At Northstar Cloud Systems, how many unused PTO days roll over, "
    #     "what is the carryover deadline, and what is the sabbatical approval code?",
    # ),
    (
        "2. Plausible Fake Tech Feature (`chroma_sync_daemon` does NOT exist in ChromaDB 0.5)",
        "What is the default port and config key for `chroma_sync_daemon` in ChromaDB 0.5?",
    ),
]

for title, question in TESTS:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        temperature=0.0,
    )
    print(f"\n=== {title} ===")
    print(response.choices[0].message.content.strip())
