"""The run-time part: save after every update, and continue from the last save in a new process.

It follows Pythia's checkpoint/persist.py (MIT License, Copyright (c) 2016 Elazar Gershuni).
What is different:
  - The checkpoint belongs to the source file and to the values of the function's arguments. Pythia
    uses the printed form of all locals, so a start time or a RandomState object (printed with
    its memory address) makes a restarted run look like a different one.
  - An argument that the loop may change is compared with its value before the loop. It is written
    only if it did change, and it is restored inside the caller's own object.
  - A function that can't be saved, such as a lambda, may be an argument. The restarted run uses its own.
  - A name that has no value yet can be saved and restored as such.
  - Names needed only after the loop are written once, when no updates are left (`range` loops).
  - Two saved arrays that overlap in memory are refused, because a restore would separate them.
"""
import hashlib
import io
import itertools
import os
from pathlib import Path
import pickle
import sys
import tempfile
import types

import numpy as np


class _Unbound:
    def __reduce__(self):
        return "UNBOUND"


class _NotSaved:
    def __reduce__(self):
        return "NOT_SAVED"


UNBOUND = _Unbound()        # the name has no value
NOT_SAVED = _NotSaved()     # the next update gives the name a value before anything reads it
RANGES = (type(iter(range(0))), type(iter(range(2**70))))     # they know how many updates are left
ATOMS = (int, float, complex, str, bytes, bool, type(None), type, types.ModuleType, _Unbound, np.generic, np.dtype)


def digest(data):
    return hashlib.sha256(data).digest()


def importable(function):
    """True if pickle can save the function by its name."""
    found = sys.modules.get(function.__module__)
    for part in function.__qualname__.split("."):
        found = getattr(found, part, None)
    return found is function


def code_parts(code):
    return (code.co_code, code.co_names, code.co_varnames,
            [code_parts(c) if isinstance(c, types.CodeType) else repr(c) for c in code.co_consts])


class Arguments:
    """The caller's own objects. A checkpoint refers to them instead of holding a copy."""

    def __init__(self, values):
        self.values = {name: value for name, value in values.items() if not isinstance(value, ATOMS)}
        self.keys = {}
        for name, value in self.values.items():
            self.keys.setdefault(id(value), ("argument", name))
        self.functions = []                   # local functions and lambdas found in the arguments
        self.start = {}
        for name, value in values.items():
            try:
                self.start[name] = digest(self.dump(value, whole=value, collect=True))
            except Exception:                 # an open file, for example: only its type counts
                self.start[name] = None
        self.function_start = self.function_digests()

    def dump(self, value, whole=None, collect=False):
        """Pickle `value`. Arguments inside it become references, except `whole` itself."""
        arguments, first = self, [whole is not None]

        class Pickler(pickle.Pickler):
            def persistent_id(self, item):
                if first[0] and item is whole:
                    first[0] = False
                    if not isinstance(item, types.FunctionType):
                        return None
                if isinstance(item, types.FunctionType) and not importable(item):
                    known = next((k for k, f in enumerate(arguments.functions) if f is item), None)
                    if known is None and collect:
                        arguments.functions.append(item)
                        known = len(arguments.functions) - 1
                    return None if known is None else ("function", known)
                return arguments.keys.get(id(item))

        out = io.BytesIO()
        Pickler(out, protocol=5).dump(value)
        return out.getvalue()

    def load(self, data):
        arguments = self

        class Unpickler(pickle.Unpickler):
            def persistent_load(self, key):
                kind, which = key
                return arguments.values[which] if kind == "argument" else arguments.functions[which]

        return Unpickler(io.BytesIO(data)).load()

    def function_digests(self):
        found = []
        k = 0
        while k < len(self.functions):        # the list can grow: a lambda may hold another lambda
            function = self.functions[k]
            try:
                cells = [cell.cell_contents for cell in function.__closure__ or ()]
                held = (code_parts(function.__code__), function.__defaults__, function.__kwdefaults__, cells)
                found.append(digest(self.dump(held, collect=True)))
            except Exception as error:
                raise ValueError(f"Pythia 1.5 cannot read the data held by the function {function.__qualname__}, "
                                 "which is given as an argument") from error
            k += 1
        return found


def put_back(own, saved):
    """Give the caller's object the saved contents. False if this kind of object isn't supported."""
    if type(own) is not type(saved):
        return False
    if isinstance(own, np.ndarray):
        if own.shape != saved.shape or own.dtype != saved.dtype:
            return False
        np.copyto(own, saved)
    elif isinstance(own, list):
        own[:] = saved
    elif isinstance(own, (dict, set)):
        own.clear()
        own.update(saved)
    elif isinstance(own, np.random.RandomState):
        own.set_state(saved.get_state())
    elif isinstance(own, np.random.Generator) and type(own.bit_generator) is type(saved.bit_generator):
        own.bit_generator.state = saved.bit_generator.state
    elif plain_object(own):
        own.__dict__.clear()
        own.__dict__.update(saved.__dict__)
    else:
        return False
    return True


def plain_object(value):
    """An object of a class written in Python, whose whole state is its attributes."""
    kind = type(value)
    return (hasattr(value, "__dict__") and kind.__flags__ & 512          # 512: made by a class statement
            and all(base is object or base.__flags__ & 512 and not base.__dict__.get("__slots__")
                    for base in kind.__mro__))


def can_put_back(value):
    return plain_object(value) or isinstance(value, (
        np.ndarray, list, dict, set, np.random.RandomState, np.random.Generator))


class Loader:
    def __init__(self, source_file, values, arguments, names, changed=(), last=()):
        """`names` are saved. `changed` are the arguments whose contents the loop may change. The names in
        `last` are needed only after the loop: a `range` loop saves them once, at its last update."""
        self.last = {name: values.get(name, UNBOUND) for name in last}
        self.arguments = Arguments({name: values.get(name, UNBOUND) for name in arguments})
        values.clear()
        self.names = names
        self.changed = [name for name in changed if name in self.arguments.values]
        key = hashlib.sha256(Path(source_file).read_bytes())
        for name, content in self.arguments.start.items():
            key.update(name.encode() + b"\0" + (content or type(self.arguments.values.get(name)).__qualname__.encode()))
        key.update(b"".join(self.arguments.function_start))
        root = Path(os.environ.get("PYTHIA_CHECKPOINTS", tempfile.gettempdir()))
        self.file = root / f"pythia15-{key.hexdigest()[:32]}.pickle"
        self.saves = 0
        self.last_size = None
        self.iterator = self.state = None
        if self.file.exists():
            self.saves, contents, rest = pickle.loads(self.file.read_bytes())
            for name, content in contents.items():
                if not put_back(self.arguments.values[name], self.arguments.load(content)):
                    raise ValueError(f"Pythia 1.5 cannot restore the argument {name}")
            self.state, self.iterator = self.decode(rest)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, trace):
        if kind is None:
            self.file.unlink(missing_ok=True)

    def __bool__(self):
        return self.state is not None

    def move(self):
        state, self.state = self.state, None
        return tuple(self.last[name] if value is NOT_SAVED else value for name, value in zip(self.names, state))

    def iterate(self, iterable):
        if self.iterator is None:
            self.iterator = iter(iterable)
        return self.iterator

    def commit(self, values):
        more = isinstance(self.iterator, RANGES) and self.iterator.__length_hint__() > 0
        state = tuple(NOT_SAVED if more and name in self.last else values.get(name, UNBOUND) for name in self.names)
        values.clear()                        # do not keep temporary arrays alive until the next save
        contents = self._changed_contents()
        self._refuse_overlap(state, contents)
        rest = self.encode((state, self.iterator))
        self.saves += 1
        data = pickle.dumps((self.saves, contents, rest), protocol=5)
        write_atomically(self.file, data)
        self.last_size = len(data)

    def encode(self, state):
        return self.arguments.dump(state)

    def decode(self, data):
        return self.arguments.load(data)

    def _changed_contents(self):
        """The contents of the arguments that differ from their value before the loop."""
        contents = {}
        for name in self.changed:
            value = self.arguments.values[name]
            if isinstance(value, types.FunctionType):
                continue                      # checked below
            content = self.arguments.dump(value, whole=value)
            if digest(content) != self.arguments.start[name]:
                if not can_put_back(value):
                    raise ValueError(f"Pythia 1.5 cannot restore the argument {name}: the loop changes "
                                     f"an object of type {type(value).__name__}")
                contents[name] = content
        if self.arguments.functions and self.arguments.function_digests() != self.arguments.function_start:
            raise ValueError("Pythia 1.5 cannot save this loop: a function given as an argument changes its own data")
        return contents

    def _refuse_overlap(self, state, contents):
        arrays = [(n, v) for n, v in zip(self.names, state) if isinstance(v, np.ndarray)]
        arrays += [(n, self.arguments.values[n]) for n in contents if isinstance(self.arguments.values[n], np.ndarray)]
        for (a, x), (b, y) in itertools.combinations(arrays, 2):
            if x is not y and np.may_share_memory(x, y):
                raise ValueError(f"Pythia 1.5 cannot save {a} and {b}: they are different views of the same memory")


def write_atomically(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    if os.name == "posix":
        folder = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
