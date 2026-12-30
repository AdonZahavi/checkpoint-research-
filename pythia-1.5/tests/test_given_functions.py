"""Loops that call a function or an object they were given. Each program is stopped after every save.

Most of these functions change something that is not visible in the call, for example their own object.
"""
import functools
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

import test_pythia15 as programs


class Model:
    def __init__(self):
        self.w = np.zeros(3)

    def step(self, x):
        self.w += x
        return x + self.w

    def step_inside(self, x):
        return self.step(x)

    def own_array(self, x):
        return self.w


class Callable(Model):
    __hash__ = None

    def __call__(self, x):
        return self.step(x)


class InPlace(Model):
    def step(self, x):
        x += 1
        return x * 1.5


def returns_what_it_holds():
    a = np.ones(3)
    return lambda x: a


def changes_its_default():
    def f(x, b=np.ones(3)):
        b += x
        return b * 1
    return f


def changes_what_it_holds():
    seen = {}

    def f(x):
        seen[len(seen)] = 1
        return x + len(seen)
    return f


def into_second(x, out):
    out[:] = x * 2
    return x + 1


def into_keyword(x, *, o):
    o += 1
    return x + o


HELPER = """
def held(f):
    return getattr(getattr(f, "__self__", f), "w", 0)

def run(f, x, n):
    y = np.zeros(3)
    for i in range(n):  # type: int
        BODY
    return x, y, held(f)
"""
CASES = {
    "method": ("x = f(x)", lambda: Model().step),
    "method that calls a method": ("x = f(x)", lambda: Model().step_inside),
    "method that returns its own array": ("z = f(x); z += 1; x = x + z", lambda: Model().own_array),
    "object that is called": ("x = f(x)", Callable),
    "object": ("x = f.step(x)", Model),
    "object, method that calls a method": ("x = f.step_inside(x)", Model),
    "object, changes its input": ("y = x; x = f.step(x)", InPlace),
    "object, returns its own array": ("z = f.own_array(x); z += 1; x = x + z", Model),
    "closure returned": ("z = f(x); z += 1; x = x + z", returns_what_it_holds),
    "default value changed": ("x = x + f(x)", changes_its_default),
    "closure changed": ("x = f(x)", changes_what_it_holds),
    "partial, holds what it changes": ("x = f(x)", lambda: functools.partial(into_keyword, o=np.ones(3))),
    "partial": ("x = f(y)", lambda: functools.partial(into_second, np.ones(3))),
    "output array": ("x = f(x, y)", lambda: into_second),
    "star": ("a = (x, y); x = f(*a)", lambda: into_second),
    "two stars": ("k = {'o': y}; x = f(x, **k)", lambda: into_keyword),
    "lambda, in place": ("x = f(x, y)", lambda: lambda a, b: b.__iadd__(a) + a),
    "lambda, output of a ufunc": ("x = f(x, y)", lambda: lambda a, b: np.add(a, 1, b) + a),
    "lambda, returns its input": ("x = f(x, y)", lambda: lambda a, b: b),
}


def main():
    failed = 0
    for version in ("static", "inputs"):
        for name, (body, make) in CASES.items():
            programs.ARGUMENTS[name] = lambda make=make: (make(), np.ones(3), 4)
            with tempfile.TemporaryDirectory() as folder:
                os.environ["PYTHIA_CHECKPOINTS"] = folder
                try:
                    save, _ = programs.try_program(name, HELPER.replace("BODY", body), Path(folder), version)
                    print("ok     ", version, name, save)
                except Exception as error:
                    failed += 1
                    print("FAILED ", version, name, type(error).__name__, error)
    sys.exit(f"{failed} failed" if failed else 0)


if __name__ == "__main__":
    main()
