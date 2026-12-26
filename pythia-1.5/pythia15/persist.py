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
import collections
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


class Whole:
    """Marks the one place in a checkpoint where the contents of an existing object are written."""

    def __init__(self, value):
        self.value = value

    def __reduce__(self):
        return Whole, (self.value,)


class Existing:
    """Objects that exist before the loop. A checkpoint refers to them instead of holding a copy."""

    def __init__(self, values):
        self.values = {name: value for name, value in values.items() if not isinstance(value, ATOMS)}
        self.keys = {}
        self.used = set()                     # the objects that the last dump referred to
        for name, value in self.values.items():
            self.keys.setdefault(id(value), ("existing", name))
        self.functions = []                   # local functions and lambdas found in the arguments
        self.start = {}
        for name, value in values.items():
            try:
                self.start[name] = digest(self.dump(Whole(value), collect=True))
            except Exception:                 # an open file, for example: only its type counts
                self.start[name] = None
        self.function_start = self.function_digests()

    def dump(self, value, collect=False):
        """Pickle `value`. Existing objects inside it become references, except in a `Whole`."""
        arguments, whole = self, [None]
        self.used = set()

        class Pickler(pickle.Pickler):
            def persistent_id(self, item):
                if isinstance(item, Whole):
                    whole[0] = item.value
                    return None
                if item is whole[0]:
                    whole[0] = None
                    if not isinstance(item, types.FunctionType):
                        return None
                if isinstance(item, types.FunctionType) and not importable(item):
                    known = next((k for k, f in enumerate(arguments.functions) if f is item), None)
                    if known is None and collect:
                        arguments.functions.append(item)
                        known = len(arguments.functions) - 1
                    return None if known is None else ("function", known)
                key = arguments.keys.get(id(item))
                if key:
                    arguments.used.add(key[1])
                return key

        out = io.BytesIO()
        Pickler(out, protocol=5).dump(value)
        return out.getvalue()

    def load(self, data):
        arguments = self

        class Unpickler(pickle.Unpickler):
            def persistent_load(self, key):
                kind, which = key
                return arguments.values[which] if kind == "existing" else arguments.functions[which]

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
    elif isinstance(own, collections.deque):
        own.clear()
        own.extend(saved)
    elif isinstance(own, (dict, set)):
        own.clear()
        own.update(saved)
        if hasattr(own, "__dict__") and own.__dict__ is not own:
            own.__dict__.clear()
            own.__dict__.update(saved.__dict__)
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
        np.ndarray, list, dict, set, collections.deque, np.random.RandomState, np.random.Generator))


NUMPY_RANDOM = "numpy's global random generator"


class Loader:
    def __init__(self, source_file, place, values, arguments, names, changed=(), last=()):
        """`place` names the loop. `names` are saved. `changed` are the names whose object exists before
        the loop and may be changed in it. The names in `last` are needed only after the loop: a
        `range` loop saves them once, at its last update."""
        self.last = {name: values.get(name, UNBOUND) for name in last}
        existing = {name: values.get(name, UNBOUND) for name in arguments}
        for name in changed:                  # an object of another kind is written in full every time
            if name not in existing and can_put_back(values.get(name)):
                existing[name] = values[name]
        existing[NUMPY_RANDOM] = np.random.mtrand._rand
        self.existing = Existing(existing)
        self.made_before = [name for name in existing if name not in arguments and name != NUMPY_RANDOM]
        values.clear()
        self.names = names
        self.changed = [name for name in [*changed, NUMPY_RANDOM] if name in self.existing.values]
        key = hashlib.sha256(Path(source_file).read_bytes() + place.encode())
        for name in arguments:
            content = self.existing.start[name]
            key.update(name.encode() + b"\0" + (content or type(self.existing.values.get(name)).__qualname__.encode()))
        key.update(b"".join(self.existing.function_start))
        root = Path(os.environ.get("PYTHIA_CHECKPOINTS", tempfile.gettempdir()))
        self.file = root / f"pythia15-{key.hexdigest()[:32]}.pickle"
        self.saves = 0
        self.last_size = None
        self.iterator = self.state = None
        if self.file.exists():
            saves, unchanged, data = pickle.loads(self.file.read_bytes())
            # Objects made before the loop were not written if the loop had not changed them. If they
            # are different this time, the checkpoint does not fit, and the training starts again.
            if all(self.existing.start.get(name) == start for name, start in unchanged.items()):
                self.saves = saves
                contents, self.state, self.iterator = self.decode(data)
                for name, content in contents.items():
                    if not put_back(self.existing.values[name], content.value):
                        raise ValueError(f"Pythia 1.5 cannot restore {name}")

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
        unchanged = {name: self.existing.start[name] for name in self.made_before if name not in contents}
        data = self.encode((contents, state, self.iterator))
        # The saved values may contain an object that the analysis takes for unchanged, for example
        # because a function was wrongly declared `@new`. Then its contents are written too.
        while more := {name: Whole(self.existing.values[name]) for name in sorted(self.existing.used - {*contents})
                       if name not in self.changed and self._differs(name)}:
            contents |= more
            data = self.encode((contents, state, self.iterator))
        self.saves += 1
        data = pickle.dumps((self.saves, unchanged, data), protocol=5)
        write_atomically(self.file, data)
        self.last_size = len(data)

    def encode(self, everything):
        return self.existing.dump(everything)

    def decode(self, data):
        return self.existing.load(data)

    def _changed_contents(self):
        """The existing objects that differ from their contents before the loop."""
        contents = {}
        for name in self.changed:
            value = self.existing.values[name]
            if isinstance(value, types.FunctionType):
                continue                      # checked below
            if self._differs(name):
                contents[name] = Whole(value)
        if self.existing.functions and self.existing.function_digests() != self.existing.function_start:
            raise ValueError("Pythia 1.5 cannot save this loop: a function given as an argument changes its own data")
        return contents

    def _differs(self, name):
        """True if an existing object is no longer what it was before the loop."""
        value = self.existing.values[name]
        used = self.existing.used
        same = digest(self.existing.dump(Whole(value))) == self.existing.start[name]
        self.existing.used = used
        if not same and not can_put_back(value):
            raise ValueError(f"Pythia 1.5 cannot restore {name}: the loop changes "
                             f"an object of type {type(value).__name__}")
        return not same

    def _refuse_overlap(self, state, contents):
        arrays = [(n, v) for n, v in zip(self.names, state) if isinstance(v, np.ndarray)]
        arrays += [(n, c.value) for n, c in contents.items() if isinstance(c.value, np.ndarray)]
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
