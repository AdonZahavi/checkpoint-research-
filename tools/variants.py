"""Find which list-stack forms Pythia 7105170 can analyse."""
import tempfile, traceback
from pathlib import Path
from instrument import generate_instrumented_file_text

V = {
"A literal fill, top-1": """
def run(n: int) -> int:
    stack = list[int]()
    for s in range(n):
        stack.append(0)
    top = 1
    total = 0
    for step in range(n):  # type: int
        top = top - 1
        e = stack[top]
        total = total + e
        stack[top] = step
        top = top + 1
    return total
""",
"B range fill": """
def run(n: int) -> int:
    stack = list[int]()
    for s in range(n):
        stack.append(s)
    top = 1
    total = 0
    for step in range(n):  # type: int
        top = top - 1
        e = stack[top]
        total = total + e
        stack[top] = step
        top = top + 1
    return total
""",
"C index by step": """
def run(n: int) -> int:
    stack = list[int]()
    for s in range(n):
        stack.append(s)
    total = 0
    for step in range(n):  # type: int
        e = stack[step]
        total = total + e
    return total
""",
"D index by int var": """
def run(n: int) -> int:
    stack = list[int]()
    for s in range(n):
        stack.append(s)
    top = n - n
    total = 0
    for step in range(n):  # type: int
        e = stack[top]
        total = total + e
        top = top + 1
    return total
""",
}
for name, src in V.items():
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "k.py"; p.write_text(src)
        try:
            code = generate_instrumented_file_text("analyze", p, "run")
            i = code.index("transaction.commit(")
            print(name, "OK", " ".join(code[i:code.index(")", i)+1].split()))
        except Exception as e:
            print(name, "FAIL", type(e).__name__, str(e).splitlines()[0][:120])
