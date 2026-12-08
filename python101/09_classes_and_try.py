# Classes, Objects & try/except (just enough to read Groq, Pydantic & common.py)

from dataclasses import dataclass

# 1. A basic class: bundles data + functions (called methods) together
class MiniModel:
    def __init__(self, name="fast"):  # constructor (runs when you create the object)
        self.name = name

    def ask(self, question):
        return f"[{self.name}] Mock answer to: {question}"

bot = MiniModel("llama-8b")
print(bot.ask("What is RAG?"))  # calling a method with `.`


# 2. `@dataclass` auto-writes `__init__` for you (used in `rag/code/common.py` for LLMResult!)
# Pydantic's `BaseModel` in Topic 3 looks almost identical to this.
@dataclass
class LLMResult:
    content: str
    total_tokens: int
    cached: bool = False

res = LLMResult(content="Use chunks + citations.", total_tokens=42)
print(f"Reply: {res.content} | tokens={res.total_tokens} | cached={res.cached}")


# 3. `try / except`: catch errors instead of crashing the whole script
# Used in RAG when an API rate-limits or the LLM outputs bad JSON!
bad_json = "{not valid json"

try:
    import json
    data = json.loads(bad_json)
except json.JSONDecodeError as err:
    print("Caught bad JSON safely ->", err)

# Try adding a `retry_count: int = 0` field to `LLMResult` and printing it!
