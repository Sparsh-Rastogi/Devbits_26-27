# Tiny helper file so 04_imports.py can import from it
# (Notice there's no "04_" at the start — Python doesn't let you import filenames starting with a number!)

def vibe_check(name="coder"):
    return f"Hey {name}, Python is actually chill once you get used to no semicolons."

def fibonacci_nth(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
