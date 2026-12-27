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
from pythia2.choose import CHANCE, ERROR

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

    def choose(self, index, arrays, squares=None):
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


class ErrorChooser(BlockChooser):
    """No minimum probability, and less is saved as the weights settle.

    A block that is saved with probability p misses (1 - p) / p updates on average. If its weights move
    by s per update, in varying directions, and the loss has curvature h there, the old copy changes the
    loss by about h s^2 (1 - p) / (2 p) per weight. The fewest saves that keep the expected total at
    `limit` have p = min(1, c sqrt(h) s), with one c for the whole model. As training settles, h s^2
    falls, so p falls. For h we use batch x Adam's average squared gradient, an approximation.

    Everything is saved at the first checkpoint and at every recalculation. While too little is known
    about the movement, recalculations come sooner: at checkpoints 1, 2, 4, 8, ... up to `every`.
    """

    def __init__(self, settings, sizes, block=BLOCK):
        self.settings = settings
        self.sizes = np.concatenate([np.diff(np.append(np.arange(0, size, block), size)) for size in sizes])
        self.starts = [np.arange(0, size, block) for size in sizes]
        self.blocks = _Blocks(sizes, self.starts, block)
        self.stride = max(1, settings.every // 10)  # movement is measured at 10 updates per interval

    def start(self, arrays):
        self.previous = [a.copy() for a in arrays]
        self.count = -1
        self.total, self.measured = 0, 0
        self.probability = None

    def recalculate(self):
        s = self.settings
        strength = np.sqrt(self.total / self.measured * s.batch / 2)
        # Anything undefined is always saved.
        strength = np.nan_to_num(strength, nan=np.inf, posinf=np.inf)
        free = (strength > 0) & np.isfinite(strength)
        c = 0.0
        while free.any():
            weight = self.sizes[free] * strength[free]
            c = weight.sum(dtype=float) / (s.limit + (weight * strength[free]).sum(dtype=float))
            still = free & (strength * c < 1)
            if (still == free).all():
                break
            free = still
        else:
            c = np.inf
        self.probability = np.where(strength > 0, 1.0, 0.0)
        self.probability[free] = c * strength[free]
        self.total, self.measured = 0, 0

    def choose(self, index, arrays, squares):
        """`squares`: Adam's average squared gradients, flat, in the order of `arrays`."""
        s = self.settings
        self.count += 1
        k = self.count
        early = k < s.every
        if self.previous is not None and (early or k % self.stride == 0):
            parts = []
            for a, before, v, starts, size in zip(arrays, self.previous, squares, self.starts, self._counts()):
                step = a - before
                step *= step
                step *= v
                parts.append(np.add.reduceat(step, starts, dtype=float) / size)
            self.total = self.total + np.concatenate(parts)
            self.measured += 1
        full = k % s.every == 0 or (early and k & (k - 1) == 0)
        if full:
            self.recalculate()
        self.previous = [a.copy() for a in arrays] if k + 1 < s.every or (k + 1) % self.stride == 0 else None
        if full:
            return None
        return np.random.default_rng([s.seed, index]).random(len(self.sizes)) < self.probability

    def _counts(self):
        return np.split(self.sizes, np.cumsum([len(x) for x in self.starts])[:-1])

    def spread(self, chosen):
        return np.repeat(chosen, self.sizes)


class _Blocks:
    """The list of (array, first weight, end), made when it is needed."""

    def __init__(self, sizes, starts, block):
        self.sizes, self.starts, self.block = sizes, starts, block
        self.first = np.cumsum([0, *(len(s) for s in starts)])

    def __len__(self):
        return int(self.first[-1])

    def __getitem__(self, b):
        if not 0 <= b < len(self):
            raise IndexError(b)
        k = int(np.searchsorted(self.first, b, side="right")) - 1
        left = int(b - self.first[k]) * self.block
        return k, left, min(left + self.block, self.sizes[k])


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
        kind = ErrorChooser if self.config.rule == ERROR else BlockChooser
        if kind is ErrorChooser and not self.config.square < self.depth:
            raise ValueError("the error rule needs Adam's average squared gradient saved with every weight")
        self.chooser = kind(self.config, [a.size for a in arrays], self.block)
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
        squares = [values[self.weights[n][self.config.square]].reshape(-1) for n in self.weights] \
            if self.config.rule == ERROR else None
        chosen = self.chooser.choose(self.index, [a.reshape(-1) for a in arrays], squares)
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
