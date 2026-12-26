"""Runtime used by the generated program. It has the interface of Pythia's own Loader."""
import hashlib
import json
import operator
import os
import pathlib
import pickle
import sys
import tempfile

import numpy as np

from pythia2.choose import SKIP, Chooser, Settings
from pythia2.journal import FileStore, full_record, partial_record, replay


def fingerprint(module, env):
    """Changes when the program or any input changes, including every array element."""
    digest = hashlib.sha256(pathlib.Path(module).read_bytes())
    for name, value in sorted(env.items()):
        digest.update(name.encode())
        digest.update(pickle.dumps(value, protocol=5))
    return digest.hexdigest()[:16]


def default_store(module, env):
    folder = pathlib.Path(os.environ.get("PYTHIA2_DIR", tempfile.gettempdir()))
    folder = folder / ("pythia2-" + fingerprint(module, env))
    folder.mkdir(parents=True, exist_ok=True)
    return FileStore(folder)


class Loader:
    # The experiments replace these two to keep checkpoints in memory and to compare rules.
    open_store = staticmethod(default_store)
    settings = None

    def __init__(self, module, env, names, weights):
        """names: the variables passed to commit. weights: {weight: [variables of the same shape
        that are saved together with it, such as its momentum]}."""
        self.names = tuple(names)
        self.weights = {w: tuple(f) for w, f in weights.items()}
        repairable = [*self.weights, *(f for fs in self.weights.values() for f in fs)]
        if len(set(repairable)) != len(repairable) or not set(repairable) <= set(self.names):
            raise ValueError("each weight must be a checkpointed variable, listed once")
        self.others = [n for n in self.names if n not in repairable]
        self.depth = max((len(f) for f in self.weights.values()), default=0)
        if any(len(f) != self.depth for f in self.weights.values()):
            raise ValueError("give every weight the same number of followers")
        self.config = self.settings or Settings(**json.loads(os.environ.get("PYTHIA2", "{}")))
        self.store = self.open_store(module, env)
        self.index = -1
        self.iterator = None
        self.chooser = None
        self.written = []
        self.restored = self._load()
        if self.restored is None and all(isinstance(env.get(n), np.ndarray) for n in self.weights):
            self._begin([env[n] for n in self.weights])

    def _load(self):
        records = self.store.load()
        if not records:
            return None
        self.index, self.iterator, others, layout, rows, source = replay(records)
        values = dict(zip(self.others, others))
        at = 0
        for name, shape in layout:
            end = at + int(np.prod(shape))
            for owner, row in zip((name, *self.weights[name]), rows):
                values[owner] = row[at:end].reshape(shape).copy()
            at = end
        old = source < self.index
        self.report = dict(checkpoint=self.index, weights=int(old.size), older=int(old.sum()),
                           oldest=int((self.index - source).max(initial=0)))
        if old.any():
            print("Pythia 2.0: APPROXIMATE recovery at checkpoint {checkpoint}: {older} of {weights} "
                  "weights come from an earlier checkpoint, at most {oldest} back".format(**self.report),
                  file=sys.stderr)
        else:
            print(f"Pythia 2.0: exact recovery at checkpoint {self.index}", file=sys.stderr)
        self._begin([values[n] for n in self.weights])
        return [values[n] for n in self.names]

    def _begin(self, arrays):
        self.chooser = Chooser(self.config, [a.size for a in arrays])
        self.chooser.start(self._flat(arrays))

    @staticmethod
    def _flat(arrays):
        return np.concatenate([a.ravel() for a in arrays]) if arrays else np.zeros(0)

    def __enter__(self):
        return self

    def __bool__(self):
        return self.restored is not None

    def move(self):
        return self.restored

    def iterate(self, iterable):
        if self.iterator is None:
            self.iterator = iter(iterable)
        return self.iterator

    def _check(self, values):
        arrays = [values[n] for n in self.weights]
        for name, followers in self.weights.items():
            for n in (name, *followers):
                a = values[n]
                if type(a) is not np.ndarray or a.dtype.kind != "f":
                    raise TypeError(f"{n} is marked as a weight but is not a floating-point array")
                if a.shape != values[name].shape:
                    raise TypeError(f"{n} must have the shape of {name}")
                if a.dtype != arrays[0].dtype:
                    raise TypeError("all weights must have the same number type")
                # Saved separately, two names for one array would come back as two arrays.
                for other, b in values.items():
                    if other != n and isinstance(b, np.ndarray) and np.may_share_memory(a, b):
                        raise TypeError(f"{n} shares memory with {other}")
        return arrays

    def commit(self, *args):
        self.index += 1
        # The last checkpoint is exact: no training is left to repair an old weight. If the
        # end of the loop cannot be seen coming, every checkpoint is exact.
        last = operator.length_hint(self.iterator, -1) <= 0
        if self.index % self.config.gap and not last:
            self.written.append(0)
            return
        values = dict(zip(self.names, args, strict=True))
        arrays = self._check(values)
        flat = self._flat(arrays)
        if self.chooser is None:
            self._begin(arrays)
        choice = self.chooser.choose(self.index, flat)
        if last:
            choice = None
        if choice is SKIP:
            self.written.append(0)
            return
        followers = [self._flat([values[self.weights[n][k]] for n in self.weights])
                     for k in range(self.depth)]
        others = [values[n] for n in self.others]
        if choice is None:
            layout = [(n, values[n].shape) for n in self.weights]
            record = full_record(self.index, self.iterator, others, layout, flat, followers)
        else:
            record = partial_record(self.index, self.iterator, others, choice, flat, followers)
        self.store.write(record, choice is None)
        self.written.append(len(record))

    def __exit__(self, kind, value, trace):
        Loader.last_written = self.written
        if kind is None:
            self.store.finish()
