"""A fresh process for the source-layout restart checks. Inputs are local audit fixtures."""
import ast
import json
import pickle
import sys
from pathlib import Path

from recovery_worker import load_kernel


if __name__ == "__main__":
    kernel, inputs, output = map(Path, sys.argv[1:])
    with inputs.open("rb") as reader:
        args = pickle.load(reader)
    run = load_kernel(kernel)
    loop, = [n for n in ast.walk(ast.parse(kernel.read_text(), type_comments=True))
             if isinstance(n, ast.For) and n.type_comment]
    executed = []

    def trace(frame, event, arg):
        if frame.f_code is not run.__code__:
            return None
        if event == "line" and frame.f_lineno == loop.body[0].lineno:
            step = frame.f_locals["step"]
            # CPython revisits the first source line of a multiline expression.
            if not executed or executed[-1] != step:
                executed.append(step)
        return trace

    sys.settrace(trace)
    try:
        result = run(*args)
    except KeyboardInterrupt as exc:
        if str(exc) != "Out of fuel":
            raise
        sys.exit(42)
    finally:
        sys.settrace(None)
        print(json.dumps(executed))
    with output.open("wb") as writer:
        pickle.dump(result, writer)
