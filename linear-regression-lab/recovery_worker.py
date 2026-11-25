"""One training process for the restart experiment. Run by verify.py."""

import argparse
import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def load_kernel(path):
    spec = importlib.util.spec_from_file_location("training_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kernel", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("updates", type=int)
    args = parser.parse_args()
    run = load_kernel(args.kernel)
    with np.load(args.data) as data:
        design, target = data["design"], data["target"]
    # Observe the actual loop variable at the first instruction of each update.
    # Keep the observer outside the analyzed function and the checkpoint payload.
    loop = next(n for n in ast.walk(ast.parse(args.kernel.read_text())) if isinstance(n, ast.For))
    observed = []

    def trace(frame, event, arg):
        if frame.f_code is not run.__code__:
            return None
        if event == "line" and frame.f_lineno == loop.body[0].lineno:
            observed.append(frame.f_locals["step"])
        return trace

    sys.settrace(trace)
    try:
        theta = run(design, target, args.updates, 0.15)
    except KeyboardInterrupt as exc:
        if str(exc) != "Out of fuel":
            raise
        print(json.dumps({"steps": observed, "interrupted": True}))
        return 42
    finally:
        sys.settrace(None)
    print(json.dumps({"steps": observed, "theta": theta.tolist()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
