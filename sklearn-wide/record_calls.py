"""Collect real calls: run scikit-learn's own tests and keep the arguments of functions with loops.

    CAPTURE_FOLDER=calls python -m pytest -p record_calls --pyargs sklearn.cluster

Nobody chooses the inputs here. They are what scikit-learn's authors test their code with. The
arguments are saved at the moment the function starts, at most once per test and `LIMIT` times per function.
"""
from collections import Counter
import importlib
import inspect
import os
from pathlib import Path
import pickle
import sys
import types

import numpy as np

from loops import all_loops

LIMIT = 6
BYTES = 3_000_000
TOOL = 4
FOLDER = Path(os.environ.get("CAPTURE_FOLDER", "calls"))
functions, seen, failed, busy = {}, {}, Counter(), [False]


def find(module, function):
    """The function itself, below any decorators."""
    owner = importlib.import_module(module)
    for part in function.split("."):
        owner = inspect.getattr_static(owner, part)
        owner = getattr(owner, "__func__", owner)
    found = inspect.unwrap(owner)
    return found if isinstance(found, types.FunctionType) else None


def started(code, offset):
    if busy[0]:
        return None
    test = os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0]
    name = functions[code]
    tests = seen.setdefault(name, set())
    if len(tests) >= LIMIT or failed[name] >= LIMIT:
        return sys.monitoring.DISABLE
    if not test or test in tests:
        return None
    busy[0] = True
    try:
        frame = sys._getframe(1)
        data = pickle.dumps({"arguments": dict(frame.f_locals), "random": np.random.get_state(), "test": test})
        if len(data) < BYTES:
            (FOLDER / f"{name}-{os.getpid()}-{len(tests)}.pickle").write_bytes(data)
            tests.add(test)
        else:
            failed[name] += 1
    except Exception:                      # for example a lambda among the arguments
        failed[name] += 1
        with (FOLDER / "not-saved.txt").open("a") as f:
            f.write(name + "\n")
    finally:
        busy[0] = False
    return None


def pytest_configure(config):
    monitor = sys.monitoring
    monitor.use_tool_id(TOOL, "capture")
    monitor.register_callback(TOOL, monitor.events.PY_START, started)
    for loop in all_loops():
        if loop.kind == "while" or loop.generator:
            continue
        try:
            function = find(loop.module, loop.function)
        except (ImportError, AttributeError):
            continue
        if function is not None:
            functions[function.__code__] = f"{loop.module}:{loop.function}"
            monitor.set_local_events(TOOL, function.__code__, monitor.events.PY_START)
