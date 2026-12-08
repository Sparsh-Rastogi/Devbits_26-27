# Imports: borrowing code from Python's built-in library or your own files
# Note: `from 3-functions.py import ...` breaks! Module names can't start with a digit, have `-`, or end in `.py`.

# 1. Import a whole built-in module
import math
import random

print("sqrt(16) =", math.sqrt(16))
print("random snack =", random.choice(["samosa", "chai", "maggi"]))

# 2. Import just one thing from a module (no `math.` prefix needed)
from math import pow

print("2^5 =", pow(2, 5))

# 3. Give a module a short nickname with `as` (in RAG you'll see `import numpy as np`)
import statistics as stats

print("average =", stats.mean([10, 20, 30]))

# 4. Import from your own file in the same folder (in RAG you'll see `from common import chat_completion`)
from helper import fibonacci_nth, vibe_check

print(vibe_check("junior"))
print("6th fibonacci =", fibonacci_nth(6))

# Try importing `datetime` and printing today's date (`datetime.date.today()`)!
