"""The checkpoint file: one full record followed by partial records.

A full record starts a new file, which replaces the old one atomically. A partial record is
appended. Each record carries its length and a checksum, so a record cut short by a crash is
ignored and the checkpoint before it is used.
"""
import os
import pathlib
import pickle
import struct
import zlib

import numpy as np

HEAD = struct.Struct("<BIII")  # kind, length of the exact part, length of the weights part, checksum
FULL, PARTIAL = 1, 2


def pack(kind, exact, weights):
    return HEAD.pack(kind, len(exact), len(weights), zlib.crc32(weights, zlib.crc32(exact))) + exact + weights


def full_record(index, iterator, others, layout, weights, followers):
    exact = pickle.dumps((index, iterator, others, layout, weights.dtype.str), protocol=5)
    return pack(FULL, exact, b"".join(a.tobytes() for a in (weights, *followers)))


def partial_record(index, iterator, others, mask, weights, followers):
    exact = pickle.dumps((index, iterator, others), protocol=5)
    # A follower (e.g. a momentum) exists for some weights only; its unused places are not saved.
    chosen = np.flatnonzero(mask)
    values = b"".join(a.take(chosen).tobytes() for a in (weights, *followers))
    return pack(PARTIAL, exact, np.packbits(mask).tobytes() + values)


def split(data):
    """The complete records in `data` and the number of bytes they occupy."""
    records, at = [], 0
    while at + HEAD.size <= len(data):
        kind, exact, weights, check = HEAD.unpack_from(data, at)
        middle = at + HEAD.size + exact
        end = middle + weights
        if end > len(data) or zlib.crc32(data[at + HEAD.size:end]) != check:
            break
        records.append((kind, data[at + HEAD.size:middle], data[middle:end]))
        at = end
    return records, at


def replay(records):
    """The state after the last record, and for each weight the checkpoint its value is from."""
    kind, exact, raw = records[0]
    if kind != FULL:
        raise ValueError("a checkpoint file must start with a full record")
    index, iterator, others, layout, dtype = pickle.loads(exact)
    rows = np.frombuffer(raw, dtype=dtype).reshape(-1, sum(int(np.prod(s)) for _, s in layout)).copy()
    source = np.full(rows.shape[1], index)
    for kind, exact, raw in records[1:]:
        if kind != PARTIAL:
            raise ValueError("only the first record may be a full one")
        index, iterator, others = pickle.loads(exact)
        edge = (rows.shape[1] + 7) // 8
        mask = np.unpackbits(np.frombuffer(raw[:edge], np.uint8), count=rows.shape[1]).astype(bool)
        rows[:, mask] = np.frombuffer(raw[edge:], dtype=dtype).reshape(len(rows), -1)
        source[mask] = index
    return index, iterator, others, layout, rows, source


class FileStore:
    def __init__(self, folder):
        self.path = pathlib.Path(folder) / "journal.bin"

    def load(self):
        if not self.path.exists():
            return []
        return split(self.path.read_bytes())[0]

    def write(self, record, full):
        if full:
            pending = self.path.with_suffix(".tmp")
            with open(pending, "wb") as f:
                f.write(record)
                f.flush()
                os.fsync(f.fileno())
            pending.replace(self.path)
            folder = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(folder)
            finally:
                os.close(folder)
        else:
            with open(self.path, "ab") as f:
                f.write(record)
                f.flush()
                os.fsync(f.fileno())

    def finish(self):
        self.path.unlink(missing_ok=True)
