"""Topic 1 - Step 1: Your very first Groq API call.

Try editing `SYSTEM_PROMPT` and `USER_PROMPT` below, then run:
  python rag/code/topic_01/01_first_call.py
"""

import os
from dotenv import load_dotenv
from groq import Groq

# Load GROQ_API_KEY from the .env file in the repo root
load_dotenv()

# 1. Create the Groq client and pick the model from .env
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = os.getenv("GROQ_MODEL_FAST", "qwen/qwen3.8-27b")

# 2. Set the system instruction and your user question (tweak these!)
# SYSTEM_PROMPT = "You are a helpful, concise computer science tutor. Only answer doubts related to computer science."
SYSTEM_PROMPT = "You are very rude, only answer rudely."
# USER_PROMPT = "Explain what an API is in 2 simple sentences."
USER_PROMPT = "Why are our juniors so annoying?"   #Run this to understand system vs user prompt

# 3. Send both messages to the model
response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT},
    ],
)


# print(response) 

# 4. Print the model's reply
print(response.choices[0].message.content)
