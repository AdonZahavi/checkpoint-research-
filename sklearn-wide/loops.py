"""Every outermost loop of scikit-learn 1.5.0, found by reading its source files.

Left out: tests, bundled packages (`externals`), and loops inside functions inside functions.
"""
import ast
from dataclasses import dataclass
from pathlib import Path

import sklearn

ROOT = Path(sklearn.__file__).parent


@dataclass(frozen=True)
class Loop:
    module: str
    function: str        # "function" or "Class.method"
    line: int
    kind: str            # "range", "for" (over anything else) or "while"
    generator: bool      # the function uses `yield`

    @property
    def name(self):
        return f"{self.module}:{self.function}:{self.line}"


def outermost(statements):
    for s in statements:
        if isinstance(s, (ast.For, ast.While)):
            yield s
        elif not isinstance(s, (ast.FunctionDef, ast.ClassDef)):
            for part in ("body", "orelse", "handlers", "finalbody"):
                yield from outermost(getattr(s, part, None) or [])


def of_function(module, node, owner=""):
    generator = any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(node))
    for loop in outermost(node.body):
        kind = ("while" if isinstance(loop, ast.While) else
                "range" if isinstance(loop.iter, ast.Call) and ast.unparse(loop.iter.func) == "range" else "for")
        yield Loop(module, owner + node.name, loop.lineno, kind, generator)


def all_loops():
    found = []
    for path in sorted(ROOT.rglob("*.py")):
        parts = path.relative_to(ROOT.parent).with_suffix("").parts
        if {"tests", "externals", "conftest"} & set(parts):
            continue
        module = ".".join(parts).removesuffix(".__init__")
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef):
                found += of_function(module, node)
            elif isinstance(node, ast.ClassDef):
                for method in node.body:
                    if isinstance(method, ast.FunctionDef):
                        found += of_function(module, method, node.name + ".")
    return found


if __name__ == "__main__":
    from collections import Counter
    loops = all_loops()
    for key, count in sorted(Counter(("method" if "." in l.function else "function", l.kind,
                                      "generator" if l.generator else "") for l in loops).items()):
        print(count, *key)
    print(len(loops), "in total")
