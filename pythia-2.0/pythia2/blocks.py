"""A cheaper Pythia 2.0 runtime: one probability per block of neighbouring weights.

The probability of a block is the average of what its weights would have had, so about as many
weights are saved. It is recalculated on the same schedule. This costs one number and one draw per
block, and the chosen weights are read as whole blocks.

The file holds one copy of the model. A chosen block overwrites its own place in it. An exact method
cannot do that, because a crash during the write leaves some blocks newer than others. Here every
recovery is such a mix already. Only the last checkpoint is exact, and only once it is completely
written. A small header with the loop position is written twice, in turn, with a checksum.
"""
import os
import pathlib
import pickle
import struct
import sys
import zlib

import numpy as np

from pythia2 import persist
from pythia2.choose import CHANCE

BLOCK = 1024
PAGE = 4096
HEAD = struct.Struct("<QII")  # checkpoints written, length, checksum


class BlockChooser:
    def __init__(self, settings, sizes, block=BLOCK):
        if settings.rule != CHANCE or settings.signal != "latest":
            raise ValueError("blocks support only the probability rule with the latest update")
        self.settings = settings
        # (array, first weight, end) of every block. A block never crosses two arrays.
        self.blocks = [(k, left, min(left + block, size))
                       for k, size in enumerate(sizes) for left in range(0, size, block)]
        self.starts = [np.arange(0, size, block) for size in sizes]
        self.previous = None
        self.age = None

    def start(self, arrays):
        self.previous = [a.copy() for a in arrays]
        self.age = None

    def recalculate(self, arrays):
        s, parts = self.settings, []
        for a, before, starts in zip(arrays, self.previous, self.starts):
            size = np.sqrt(np.mean(np.square(a, dtype=float)))
            step = np.abs(np.subtract(a, before))
            settled = step == 0
            with np.errstate(divide="ignore", invalid="ignore"):
                step /= size * s.scale
            step[settled] = 0
            np.nan_to_num(step, copy=False, nan=1, posinf=1)
            np.minimum(step, 1, out=step)
            parts.append(np.add.reduceat(step, starts) / np.diff(np.append(starts, a.size)))
        self.probability = s.low + (s.high - s.low) * np.concatenate(parts)

    def choose(self, index, arrays):
        """`arrays` are flat. None: save everything. Otherwise a mask of the blocks to save."""
        if self.age is None or self.age + 1 >= self.settings.every:
            self.recalculate(arrays)
            self.age, chosen = 0, None
        else:
            self.age += 1
            chosen = np.random.default_rng([self.settings.seed, index]).random(len(self.blocks)) < self.probability
        # Movement is measured over one update, so the older values are needed only just before.
        self.previous = [a.copy() for a in arrays] if self.age + 1 >= self.settings.every else None
        return chosen

    def spread(self, chosen):
        """The mask of single weights for a mask of blocks."""
        return np.repeat(chosen, [end - left for _, left, end in self.blocks])


class InPlaceFile:
    def __init__(self, folder):
        self.path = pathlib.Path(folder) / "model.bin"
        self.file = None

    def load(self):
        """(header, data) of the newest complete header, or None."""
        if not self.path.exists():
            return None
        raw = self.path.read_bytes()
        self.slot, = struct.unpack_from("<Q", raw)
        best = None
        for k in (0, 1):
            at = PAGE + k * self.slot
            count, size, check = HEAD.unpack_from(raw, at)
            body = raw[at + HEAD.size:at + HEAD.size + size]
            if count and len(body) == size and zlib.crc32(body, count & 0xFFFFFFFF) == check:
                if best is None or count > best[0]:
                    best = count, body
        if best is None:
            raise ValueError(f"no complete header in {self.path}")
        self.count = best[0]
        self.file = os.open(self.path, os.O_RDWR)
        return best[1], raw[PAGE + 2 * self.slot:]

    def _header(self, body):
        self.count += 1
        if HEAD.size + len(body) > self.slot:
            raise ValueError("the variables that are not weights grew too much for this file")
        check = zlib.crc32(body, self.count & 0xFFFFFFFF)
        os.pwrite(self.file, HEAD.pack(self.count, len(body), check) + body, PAGE + self.count % 2 * self.slot)

    def create(self, body, pieces):
        pending = self.path.with_suffix(".tmp")
        self.count, self.slot = 0, (2 * len(body) // PAGE + 2) * PAGE
        self.file = os.open(pending, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        os.pwrite(self.file, struct.pack("<Q", self.slot), 0)
        os.pwrite(self.file, bytes(2 * self.slot), PAGE)
        self._write(pieces)
        self._header(body)
        os.fsync(self.file)
        pending.replace(self.path)
        folder = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)

    def _write(self, pieces):
        for at, buffers in pieces:
            at += PAGE + 2 * self.slot
            if os.pwritev(self.file, buffers, at) != sum(b.nbytes for b in buffers):
                raise OSError("incomplete write")

    def update(self, body, pieces, exact):
        self._write(pieces)
        if exact:
            os.fsync(self.file)  # the header must not claim an exact model before it is there
        self._header(body)
        os.fsync(self.file)

    def finish(self):
        if self.file is not None:
            os.close(self.file)
            self.file = None
        self.path.unlink(missing_ok=True)


def open_file(module, env):
    return InPlaceFile(persist.default_store(module, env).path.parent)


class Loader(persist.Loader):
    open_store = staticmethod(open_file)
    block = BLOCK

    def _load(self):
        found = self.store.load()
        if found is None:
            return None
        self.index, self.iterator, others, layout, dtype, self.block, self.source = pickle.loads(found[0])
        values = dict(zip(self.others, others))
        for owner, shape in layout:
            for name in (owner, *self.weights[owner]):
                values[name] = np.empty(shape, dtype)
        self._begin([values[n] for n in self.weights])
        data = np.frombuffer(found[1], dtype)
        for at, buffers in self._pieces(values, range(len(self.chooser.blocks))):
            at //= data.itemsize
            for b in buffers:
                b[:] = data[at:at + b.size]
                at += b.size
        self.chooser.start([values[n].ravel() for n in self.weights])
        sizes = np.array([end - left for _, left, end in self.chooser.blocks])
        old = self.source < self.index
        self.report = dict(checkpoint=self.index, weights=int(sizes.sum()), older=int(sizes[old].sum()),
                           oldest=int((self.index - self.source).max(initial=0)))
        # A crash during a write can leave blocks one checkpoint newer than the header says.
        print("Pythia 2.0, blocks: recovery at checkpoint {checkpoint}, {older} of {weights} weights are from an "
              "earlier checkpoint, at most {oldest} back".format(**self.report), file=sys.stderr)
        return [values[n] for n in self.names]

    def _begin(self, arrays):
        self.chooser = BlockChooser(self.config, [a.size for a in arrays], self.block)
        self.chooser.start([a.ravel() for a in arrays])
        # A block is stored with its followers, so its place depends only on the blocks before it.
        width = arrays[0].itemsize * (1 + self.depth) if arrays else 0
        self.offsets = np.cumsum([0, *(end - left for _, left, end in self.chooser.blocks)]) * width

    def _pieces(self, values, chosen):
        rows = [[values[n].reshape(-1) for n in (w, *f)] for w, f in self.weights.items()]
        for b in chosen:
            k, left, end = self.chooser.blocks[b]
            yield int(self.offsets[b]), [row[left:end] for row in rows[k]]

    def commit(self, *args):
        self.index += 1
        last = persist.operator.length_hint(self.iterator, -1) <= 0
        if self.index % self.config.gap and not last:
            self.written.append(0)
            return
        values = dict(zip(self.names, args, strict=True))
        arrays = self._check(values)
        if not all(values[n].flags.c_contiguous for w, f in self.weights.items() for n in (w, *f)):
            raise TypeError("weights must be stored row by row without gaps")
        if self.chooser is None:
            self._begin(arrays)
        chosen = self.chooser.choose(self.index, [a.reshape(-1) for a in arrays])
        if chosen is None or last or self.store.file is None:
            chosen = np.ones(len(self.chooser.blocks), bool)
            self.source = np.full(len(chosen), self.index)
        else:
            self.source[chosen] = self.index
        chosen = np.flatnonzero(chosen)
        body = pickle.dumps((self.index, self.iterator, [values[n] for n in self.others],
                             [(n, values[n].shape) for n in self.weights], arrays[0].dtype.str if arrays else "f4",
                             self.block, self.source), protocol=5)
        pieces = self._pieces(values, chosen)
        if self.store.file is None:
            self.store.create(body, pieces)
        else:
            self.store.update(body, pieces, last)
        sizes = np.diff(self.offsets)
        self.written.append(int(sizes[chosen].sum()) + HEAD.size + len(body))
