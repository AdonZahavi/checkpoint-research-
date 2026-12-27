"""Run one generated trainer in a fresh process and observe its actual update indices."""
import ast
import json
import os
from pathlib import Path
import signal
import sys

import numpy as np
from recovery_worker import load_kernel


def main():
    kernel, inputs, folder = map(Path, sys.argv[1:])
    run = load_kernel(kernel)
    with np.load(inputs) as data:
        args = [a.item() if a.ndim == 0 else a for a in (data[k] for k in data.files)]
    function = next(n for n in ast.parse(kernel.read_text(), type_comments=True).body
                    if isinstance(n, ast.FunctionDef) and n.name == "run")
    # The marked training loop (as in style_worker.py); run may contain other small loops.
    loop, = [n for n in ast.walk(function) if isinstance(n, ast.For) and n.type_comment]
    first_line = loop.body[0].lineno
    steps = []
    kill_at = int(os.environ.get("BENCH_KILL_BEFORE_STEP", "-1"))

    def trace(frame, event, arg):
        if frame.f_code is not run.__code__:
            return None
        if event == "line" and frame.f_lineno == first_line:
            step = frame.f_locals["step"]
            if step == kill_at:
                os.kill(os.getpid(), signal.SIGKILL)
            steps.append(step)
        return trace

    sys.settrace(trace)
    try:
        result = run(*args)
    except KeyboardInterrupt as exc:
        if str(exc) != "Out of fuel":
            raise
        print(json.dumps(steps))
        return 42
    finally:
        sys.settrace(None)
    np.savez(folder/"state.npz", *result)
    print(json.dumps({"steps": steps, "container": type(result).__name__}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
