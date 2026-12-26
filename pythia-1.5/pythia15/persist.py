"""The run-time part: save after every update, and continue from the last save in a new process.

It follows Pythia's checkpoint/persist.py (MIT License, Copyright (c) 2016 Elazar Gershuni).
What is different:
  - the checkpoint belongs to the source file and the values of the function's arguments. Pythia
    uses the printed form of all locals, so a start time or a RandomState object (printed with
    its memory address) makes a restarted run look like a different one
  - a name that has no value yet can be saved and restored as such
  - two saved arrays that overlap in memory are refused, because a restore would separate them
"""
import hashlib
import itertools
import os
from pathlib import Path
import pickle
import tempfile

import numpy as np


class _Unbound:
    def __reduce__(self):
        return "UNBOUND"


UNBOUND = _Unbound()


class Loader:
    def __init__(self, source_file, values, arguments, names):
        digest = hashlib.sha256(Path(source_file).read_bytes())
        for name in arguments:
            value = values.get(name, UNBOUND)      # an argument may have been deleted
            try:
                content = pickle.dumps(value, protocol=5)
            except Exception:                 # for example a lambda: only its type counts
                content = type(value).__qualname__.encode()
            digest.update(name.encode() + b"\0" + hashlib.sha256(content).digest())
        root = Path(os.environ.get("PYTHIA_CHECKPOINTS", tempfile.gettempdir()))
        self.file = root / f"pythia15-{digest.hexdigest()[:32]}.pickle"
        values.clear()
        self.names = names
        self.saves = 0
        self.last_size = None
        self.iterator = self.state = None
        if self.file.exists():
            with self.file.open("rb") as handle:
                self.saves, self.state, self.iterator = pickle.load(handle)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, trace):
        if kind is None:
            self.file.unlink(missing_ok=True)

    def __bool__(self):
        return self.state is not None

    def move(self):
        state, self.state = self.state, None
        return state

    def iterate(self, iterable):
        if self.iterator is None:
            self.iterator = iter(iterable)
        return self.iterator

    def commit(self, values):
        state = tuple(values.get(name, UNBOUND) for name in self.names)
        values.clear()                        # do not keep temporary arrays alive until the next save
        self._refuse_overlap(state)
        self.saves += 1
        data = pickle.dumps((self.saves, state, self.iterator), protocol=5)
        write_atomically(self.file, data)
        self.last_size = len(data)

    def _refuse_overlap(self, state):
        arrays = [(n, v) for n, v in zip(self.names, state) if isinstance(v, np.ndarray)]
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
