# Functions: reusable blocks of code (so you don't copy-paste 10 times)

# Notice we pass inputs in () and send an answer back with `return`
def fibonacci(n):
    a, b = 0, 1
    seq = []
    for _ in range(n):  # `_` just means "I don't care about the loop variable"
        seq.append(a)
        a, b = b, a + b
    return seq

print("First 7 fib numbers:", fibonacci(7))


# Default arguments + keyword arguments
# You will see this EVERYWHERE in RAG, like: chat_completion(messages, model="fast", temperature=0.2)
def order_chai(cups=1, snack="samosa"):
    return f"Serving {cups} cup(s) of chai with {snack}"

print(order_chai())                         # uses both defaults
print(order_chai(3))                        # changes cups, keeps snack="samosa"
print(order_chai(snack="vada pav", cups=2)) # keyword args: order doesn't matter!


# Type hints (: str, -> int)
# Python doesn't force types like C++ does, these are just labels for humans & editors
def add_score(current: int, bonus: int = 5) -> int:
    return current + bonus

print("Score:", add_score(10))


# Try writing a function `is_even(x)` that returns True/False, and call it in a loop!
