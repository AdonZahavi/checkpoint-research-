"""The run-time part: save after every update, and continue from the last save in a new process.

It follows Pythia's checkpoint/persist.py (MIT License, Copyright (c) 2016 Elazar Gershuni).
What is different:
  - The checkpoint belongs to the source file and to the values of the function's arguments. Pythia
    uses the printed form of all locals, so a start time or a RandomState object (printed with
    its memory address) makes a restarted run look like a different one.
  - An argument that the loop may change is written with everything inside it, and restored in place.
    The analysis decides this before the loop starts. Nothing is compared while the loop runs.
  - A function that can't be saved, such as a lambda, may be an argument. The restarted run uses its own.
  - A name that has no value yet can be saved and restored as such.
  - Names needed only after the loop are written once, when no updates are left (`range` loops).
  - Saved arrays that share memory still share it after a restore. If that is impossible, the loop
    is refused.
"""
import collections
import dis
import functools
import gc
import hashlib
import importlib
import inspect
import io
import itertools
import marshal
import os
from pathlib import Path
import pickle
import random
import re
import struct
import sys
import tempfile
import threading
import types

import numpy as np


class _Unbound:
    def __reduce__(self):
        return "UNBOUND"


class _NotSaved:
    def __reduce__(self):
        return "NOT_SAVED"


CALL = "pythia_call"
UNBOUND = _Unbound()        # the name has no value
NOT_SAVED = _NotSaved()     # the next update gives the name a value before anything reads it
RANGES = (type(iter(range(0))), type(iter(range(2**70))))     # they know how many updates are left
LIBRARIES = ("builtins", "numpy", "scipy", "pandas")      # reading an object of these classes does not change it
ATOMS = (int, float, complex, str, bytes, bool, type(None), type, types.ModuleType, _Unbound, np.generic, np.dtype)


DICT_VIEWS = {type(getattr(kind(), name)()): (kind, name) for kind in (dict, collections.OrderedDict) for name in ("keys", "values", "items")}
PLAIN = frozenset((int, float, complex, bool, str, bytes, type(None)))
CONTAINERS = frozenset((list, dict, set, np.ndarray))
LOCKS = type(threading.Lock()), type(threading.RLock())


def digest(*parts):
    found = hashlib.sha256()
    for data in parts:
        found.update(data)
    return found.digest()


def viewed(view):
    """The dict that `d.keys()`, `d.values()` or `d.items()` looks at."""
    return gc.get_referents(view)[0]


def dict_view(kind, name, value):
    return getattr(kind, name)(value)


def is_function(value):
    """A Python function, or a tool without data that the training needs: a compiled function from
    Cython or Fortran, a lock, or joblib's object that runs work in parallel."""
    return function_kind(type(value))


@functools.lru_cache(maxsize=None)
def function_kind(kind):
    return (issubclass(kind, (types.FunctionType, *LOCKS)) or kind.__name__ in ("cython_function_or_method", "fortran")
            or any(base.__module__ == "joblib.parallel" for base in kind.__mro__))


@functools.lru_cache(maxsize=None)
def is_atom(kind):
    return issubclass(kind, ATOMS)


def importable(function):
    """True if pickle can save the function by its name."""
    found = sys.modules.get(getattr(function, "__module__", None))
    for part in getattr(function, "__qualname__", "?").split("."):
        found = getattr(found, part, None)
    return found is function


def code_parts(code):
    return (code.co_code, code.co_names, code.co_varnames,
            tuple(code_parts(c) if isinstance(c, types.CodeType) else repr(c) for c in code.co_consts))


def bounds(array):
    """The first byte of an array in memory, and the byte after its last one."""
    low = high = array.__array_interface__["data"][0]
    for length, stride in zip(array.shape, array.strides):
        low, high = low + min(0, (length - 1) * stride), high + max(0, (length - 1) * stride)
    return low, high + array.itemsize


def share_memory(x, y):
    if not np.may_share_memory(x, y):
        return False
    try:
        return np.shares_memory(x, y, max_work=100_000)
    except np.exceptions.TooHardError:
        return True


def owner(array):
    """The array that holds the memory of a view."""
    while isinstance(array.base, np.ndarray):
        array = array.base
    return array


def subclass(array):
    """True for a matrix, a masked array and others that are an ordinary array with a class, and maybe attributes, on top."""
    kind = type(array)
    return (isinstance(array, np.ndarray) and kind is not np.ndarray and array.dtype != object
            and kind.__reduce__ in (np.ndarray.__reduce__, np.ma.MaskedArray.__reduce__))


def with_class(array, kind, attributes):
    new = array.view(kind)
    if attributes:
        vars(new).clear()
        vars(new).update(attributes)
    return new


def view_of(array, offset, shape, strides, dtype, layout=None, read_only=False):
    """The part of `array` whose first number is `offset` bytes after its first byte. An array with gaps in memory, such as
    `x[::2]`, has a `layout`: its strides. The part is then taken from the array that holds the memory."""
    if layout is not None:
        if array.strides != layout or not owner(array).flags.forc:
            raise ValueError("Pythia 1.5 cannot restore an array: its place in memory is different after the restart")
        offset += bounds(array)[0] - bounds(owner(array))[0]
        array = owner(array)
    memory = np.asarray(array).reshape(-1, order="A").view(np.uint8)
    part = np.ndarray(shape, dtype, memory, offset, strides)
    if read_only:
        part.flags.writeable = False
    return part


def place_in(array, part):
    """The arguments that let `view_of` find `part` in `array`. None if it can't."""
    (low, high), (first, last) = bounds(array), bounds(part)
    if low <= first and last <= high and owner(array).flags.forc and (array.flags.forc or array.flags.writeable):
        kind = part.dtype.str if part.dtype.kind in "biufc" else part.dtype
        place = part.__array_interface__["data"][0] - low, part.shape, part.strides, kind    # from its first number
        layout = None if array.flags.forc else array.strides
        read_only = array.flags.writeable and not part.flags.writeable
        return (*place, layout, True) if read_only else (*place, layout) if layout else place
    return None


def plain_object(value):
    """An object of a class written in Python, whose whole state is its attributes."""
    kind = type(value)
    if kind is types.SimpleNamespace:
        return True
    return (hasattr(value, "__dict__")
            and kind.__reduce_ex__ is object.__reduce_ex__ and kind.__reduce__ is object.__reduce__
            and all(base is object or base.__flags__ & 512               # not built into Python
                    and base.__basicsize__ <= object.__basicsize__ + 16  # no data outside the attributes
                    and not base.__dict__.get("__slots__")
                    for base in kind.__mro__))


def can_put_back(value):
    return (isinstance(value, (np.ndarray, list, dict, set, collections.deque, io.BytesIO, io.StringIO,
                               np.random.RandomState, np.random.Generator, random.Random)) or plain_object(value))


def own_pickling(value):
    """True if the class decides itself what is saved, like a pandas DataFrame or a scikit-learn model."""
    kind = type(value)
    return hasattr(kind, "__setstate__") and kind.__getstate__ is not object.__getstate__


class Whole:
    """Marks an object that is written itself, not as a reference."""

    def __init__(self, value):
        self.value = value

    def __reduce__(self):
        return whole, (self.value,)


def whole(value):
    return value


def contents(value, compare=False):
    """What an object holds, in a form that `put_back` can use. The objects inside it are not copied."""
    more = tuple(vars(value).items()) if hasattr(value, "__dict__") else ()
    if isinstance(value, np.ndarray):
        if value.dtype != object and isinstance(value, np.ma.MaskedArray) and subclass(value):
            return Whole(np.asarray(value)), more           # the mask is an array of its own
        return tuple(value.ravel().tolist()) if value.dtype == object else Whole(np.asarray(value) if subclass(value) else value)
    if isinstance(value, (list, collections.deque, tuple)):
        return tuple(value), more
    if isinstance(value, dict):
        return tuple(value.items()), more
    if isinstance(value, set):
        return tuple(sorted(value, key=repr) if compare else value), more
    if isinstance(value, np.random.RandomState):
        return value.get_state()
    if isinstance(value, random.Random):
        return value.getstate()
    if isinstance(value, np.random.Generator):
        # How many generators were made from it with `spawn` is not part of its state.
        state, spawned = value.bit_generator.state, children(value)
        return state | {"children": spawned} if spawned else state
    if isinstance(value, (io.BytesIO, io.StringIO)):
        return Whole(value.__getstate__())
    if plain_object(value) and own_pickling(value):
        state = value.__getstate__()
        if not isinstance(state, dict):
            return Whole(state)
        known = {id(item) for item in vars(value).values()}     # the rest was made just now
        return tuple((name, item if id(item) in known or isinstance(item, ATOMS) else Whole(item))
                     for name, item in state.items())
    return more if plain_object(value) else Whole(value)


def own_attributes(value):
    """True for an array of a class that adds attributes and does not say how they are saved: pickle would lose them."""
    return (isinstance(value, np.ndarray) and type(value).__reduce__ is np.ndarray.__reduce__
            and bool(getattr(value, "__dict__", None)) and not type(value).__module__.startswith("numpy"))


def children(generator):
    return getattr(getattr(generator.bit_generator, "seed_seq", None), "n_children_spawned", 0)


def put_back(own, saved):
    """Give an existing object the saved contents."""
    if isinstance(own, np.ndarray):
        if isinstance(own, np.ma.MaskedArray) and isinstance(saved, tuple) and own.dtype != object:
            saved, attributes = saved
            vars(own).clear()
            vars(own).update(attributes)
            own = np.asarray(own)
        if own.dtype == object:
            own.flat = np.fromiter(saved, dtype=object, count=len(saved))
        elif own.flags.writeable:
            np.copyto(own, saved)
        elif own.tobytes() != saved.tobytes():
            raise ValueError("Pythia 1.5 cannot restore an array that is read-only")
    elif isinstance(own, np.random.RandomState):
        own.set_state(saved)
    elif isinstance(own, random.Random):
        own.setstate(saved)
    elif isinstance(own, np.random.Generator):
        more = saved.pop("children", 0) - children(own)
        own.bit_generator.state = saved
        if more:
            own.bit_generator.seed_seq.spawn(more)
    elif isinstance(own, (io.BytesIO, io.StringIO)):
        own.__setstate__(saved)
    elif plain_object(own) and own_pickling(own) and not isinstance(own, (list, dict, set, collections.deque)):
        new = object.__new__(type(own))
        new.__setstate__(dict(saved) if isinstance(saved, tuple) else saved)
        vars(own).clear()
        vars(own).update(vars(new))
    else:
        attributes = saved
        if isinstance(own, (list, dict, set, collections.deque)):
            items, attributes = saved
            own.clear()
            if isinstance(own, dict):
                for key, value in items:      # `update` of a Counter would count the pairs
                    own[key] = value
            else:
                own.update(items) if isinstance(own, set) else own.extend(items)
        if hasattr(own, "__dict__"):
            vars(own).clear()
            vars(own).update((sys.intern(name), value) for name, value in attributes)


class Existing:
    """Objects that exist before the loop, and all objects inside them that a loop can change.

    Each has a key: the name through which it was found first, and its place in the order of finding,
    which is the same after a restart. The analysis names the objects that the loop may change. They
    and everything inside them are `covered`: every checkpoint holds their contents, and a restart
    puts these back into the restarted run's own object, so everything that is linked to it stays
    linked. Nothing is compared while the loop runs.

    An object of any other kind, such as scikit-learn's compiled `Tree`, can't be filled again. It
    counts as part of the object that holds it and is written with it."""

    def __init__(self, values, changed=(), more=(), known=None):
        """With `known`, the objects that it found already are not read again."""
        self.objects = {}                     # key -> object
        self.keys = {}                        # id of the object -> key
        self.number = {}                      # key -> number, which is what a checkpoint contains
        self.others = set()                   # keys of the objects of other kinds
        self.before = {}                      # key -> digest of the contents before the loop, None if unreadable
        self.count = collections.Counter()    # how many objects were found inside each name
        self.used = set()                     # the keys that the last dump referred to
        self.holds = {}                       # key -> keys of the objects directly inside
        self.covered = self.written = ()
        self.arrays = None
        self.start = {}                       # name -> digest of everything found through this name
        if known:
            self.objects, self.keys, self.number = dict(known.objects), dict(known.keys), dict(known.number)
            self.others, self.before, self.count = set(known.others), dict(known.before), known.count.copy()
        for name, value in values.items():
            if isinstance(value, ATOMS):
                self.start[name] = self._digest(value, name)
            else:
                self.keys.setdefault(id(value), (name, 0))
                self.objects[name, 0] = value
                self.number[name, 0] = len(self.number)
        for name, value in values.items():
            if not isinstance(value, ATOMS):
                self.start[name] = self._find(name)
        self.arrays = [(key, a, *bounds(a)) for key, a in self.objects.items()
                       if isinstance(a, np.ndarray) and a.dtype != object and a.size]
        self.shapes = {key: (a.shape, a.dtype) for key, a in self.objects.items() if isinstance(a, np.ndarray)}
        self.cover(changed, more)

    def cover(self, names, more=()):
        """Fix, before the first update, which objects every checkpoint holds."""
        covered, todo = set(), [self.key_of(self.objects[name, 0]) for name in names if (name, 0) in self.objects]
        todo += [self.keys.get(id(value), (name, 0)) for name, value in more]
        while todo:
            key = todo.pop()
            if key not in covered:
                covered.add(key)
                todo.extend(self.holds.get(key, ()))
        for key in covered:
            value = self.objects[key]
            if own_attributes(value):
                raise ValueError(f"Pythia 1.5 cannot save the attributes of {key[0]}, an array of the class {type(value).__name__}")
            if is_function(value):
                if isinstance(value, types.FunctionType) and rebinds(value.__code__):
                    raise ValueError(f"Pythia 1.5 cannot save this loop: the function {value.__qualname__}, "
                                     "which is given as an argument, may change its own data")
            elif key not in self.others and not (can_put_back(value) or isinstance(value, FIXED)
                                                or importable(value)):
                raise ValueError(f"Pythia 1.5 cannot restore {key[0]}: the loop may change "
                                 f"an object of type {type(value).__name__}")
        self.covered = covered
        self.written = [key for key, value in self.objects.items()
                        if key in covered and can_put_back(value) and not is_function(value)]

    def key_of(self, value):
        return self.keys[id(value)]

    def _find(self, name):
        """Look through everything inside `name`."""
        everything = []
        for number in itertools.count():
            if (name, number) not in self.objects:
                break
            value = self.objects[name, number]
            self.used = set()
            try:
                self.before[name, number] = self._digest(value, name)
            except Exception:                 # an open file, for example: only its type counts
                self.before[name, number] = None
            self.holds[name, number] = self.used
            everything.append(self.before[name, number] or type(value).__qualname__.encode())
        return digest(b"".join(everything))

    def _digest(self, value, name=None):
        kind = type(value)                    # short, for inputs with many small lists: numbers and strings refer to nothing
        if kind is list and PLAIN.issuperset(map(type, value)) or (
                kind is dict and PLAIN.issuperset(map(type, value)) and PLAIN.issuperset(map(type, value.values()))):
            return digest(kind.__name__.encode() + b" " + marshal.dumps(value, 2))
        if isinstance(value, ATOMS):
            inside = value
        elif isinstance(value, types.FunctionType):
            inside = (code_parts(value.__code__), value.__defaults__, tuple((value.__kwdefaults__ or {}).items()),
                      tuple(cell_contents(cell) for cell in value.__closure__ or ()))
        elif isinstance(value, types.MethodType):
            inside = value.__func__, value.__self__
        elif isinstance(value, functools.partial):
            inside = value.func, value.args, value.keywords
        elif type(value) in DICT_VIEWS:
            inside = viewed(value)
        elif is_function(value):
            inside = getattr(value, "__name__", "")
        else:
            inside = contents(value, compare=True)
            if not (isinstance(value, (list, dict, set, tuple, collections.deque)) or plain_object(value)
                    or isinstance(value, np.ndarray) and (value.dtype == object or isinstance(value, np.ma.MaskedArray))):
                name = None                   # `contents` made new objects, which are not to be found
        return digest(type(value).__qualname__.encode(), *self.dump(inside, find=name, compare=True))

    def dump(self, value, find=None, compare=False, start=None):
        """Pickle `value`, with references to the existing objects in it. The result is a list: a table of the arrays,
        the pickle, and the memory of each array, which is not copied.

        With `find`, objects seen for the first time become existing objects, found through this name.
        With `compare` the result is only for a digest. Everything found inside `start` is written,
        even an existing object that is not covered; without `start` those are only referred to."""
        self.used = set()
        shared = {}                           # id of the owner of memory that several new arrays use -> this memory as an array
        while True:
            out = io.BytesIO()
            pickler = Pickler(out, self, find, compare, shared, start)
            pickler.dump(value)
            done = 0
            while done < len(pickler.todo):
                key = list(pickler.todo)[done]
                done += 1
                pickler.dump((self.number[key], contents(self.objects[key])))
            if compare or not (more := {k: a for k, a in pickler.overlaps().items() if k not in shared}):
                table = pickle.dumps(pickler.table, protocol=3)
                return [struct.pack("<I", len(table)), table, out.getbuffer(), *[m.raw() for m in pickler.memories]]
            shared |= more

    def load(self, data):
        data = memoryview(data)
        start = 4 + struct.unpack_from("<I", data)[0]
        table = pickle.loads(data[4:start])
        lengths = [entry if isinstance(entry, int) else entry[0] for entry in table]
        end = at = len(data) - sum(lengths)
        arrays, memories = [], []
        for entry, length in zip(table, lengths):
            memory = bytearray(data[at:at + length])
            at += length
            if isinstance(entry, int):        # an array of a rarer kind, which NumPy's own functions wrote
                memories.append(memory)
                continue
            _, kind, shape, *flags = entry
            arrays.append(np.frombuffer(memory, kind).reshape(shape, order="F" if "F" in flags else "C"))
            if "read-only" in flags:
                arrays[-1].flags.writeable = False
        file = io.BytesIO(data[start:end])
        unpickler = Unpickler(file, self, arrays, memories)
        value = unpickler.load()
        while file.tell() < end - start:      # objects of saved names that existed before the loop
            number, content = unpickler.load()
            put_back(unpickler.objects[number], content)
        return value

    def reference(self, item, find):
        """The reference to an item in a pickle, or None if the item itself is written."""
        if type(item) not in CONTAINERS and is_function(item) and importable(item):
            return None
        key = self.keys.get(id(item))
        if isinstance(item, (tuple, frozenset, types.BuiltinFunctionType)) and key is None:
            return None
        if key is None and find is not None:
            self.count[find] += 1
            key = self.keys[id(item)] = find, self.count[find]
            self.objects[key] = item
            self.number[key] = len(self.number)
            if not can_put_back(item) and not is_function(item):
                self.others.add(key)
        if key is None:
            return None
        self.used.add(key)
        return self.number[key]

    def view(self, item):
        """The reference to part of an existing array, or None if `item` has its own memory."""
        blocked = None
        first, last = bounds(item)
        for key, array, low, high in self.arrays or ():
            if first < high and low < last and share_memory(array, item):
                place = place_in(array, item)
                if place is not None:         # also in an array that no checkpoint holds: it is the same after a restart
                    self.used.add(key)
                    return "view", self.number[key], *place
                blocked = key if key in self.covered else blocked
        if blocked:
            raise ValueError(f"Pythia 1.5 cannot save this loop: an array shares memory with {blocked[0]}")
        return None

    def rest(self):
        """Identifies the contents before the loop of all objects that no checkpoint holds."""
        parts = [repr((key, type(value).__qualname__, None if key in self.covered else self.before.get(key)))
                 for key, value in self.objects.items() if key[0] not in (NUMPY_RANDOM, PYTHON_RANDOM)]
        return digest("".join(parts).encode())[:16]

    def now(self):
        """The contents of the covered objects."""
        for key in self.written:
            value = self.objects[key]
            if key in self.shapes and self.shapes[key] != (value.shape, value.dtype):
                raise ValueError(f"Pythia 1.5 cannot restore {key[0]}: the loop changes the shape of an array")
        return tuple(contents(self.objects[key]) for key in self.written)


FIXED = (tuple, frozenset, range, slice, functools.partial, types.MethodType, types.BuiltinFunctionType, re.Pattern, *DICT_VIEWS)


def cell_contents(cell):
    try:
        return cell.cell_contents
    except ValueError:                        # no value yet
        return UNBOUND


def rebinds(code, names=None):
    """True if a function gives a new value to a name of the function around it."""
    names = code.co_freevars if names is None else names
    return (any(i.opname in ("STORE_DEREF", "DELETE_DEREF") and i.argval in names for i in dis.get_instructions(code))
            or any(rebinds(c, set(c.co_freevars) & set(names)) for c in code.co_consts if isinstance(c, types.CodeType)))


FUNCTIONS = types.FunctionType, types.BuiltinFunctionType
# The functions that every saved array needs to come back. NumPy's own are taken from two arrays.
HELPERS = {whole, view_of, with_class, dict_view, np.zeros(1).__reduce_ex__(5)[0], np.zeros((4, 4))[::2, ::2].__reduce_ex__(5)[0]}


class Pickler(pickle.Pickler):
    def __init__(self, out, existing, find, compare, shared, start=None):
        super().__init__(out, protocol=5, buffer_callback=self.keep)
        self.table, self.memories, self.place = [], [], {}
        self.existing, self.find, self.compare, self.shared = existing, find, compare, shared
        self.itself = None
        self.start, self.values, self.todo = start, False, {}
        self.new = {}

    def keep(self, memory):
        """Called by pickle for the memory of an array that `array` leaves to NumPy's own functions."""
        self.table.append(memory.raw().nbytes)
        self.memories.append(memory)

    def array(self, item):
        """Put an ordinary array into the table, where it costs one short line. The result is its place, or None
        if it is of a rarer kind."""
        if id(item) not in self.place:
            flags = item.flags
            if type(item) is not np.ndarray or item.dtype.kind not in "biufc" or not flags.forc or not item.size:
                return None
            more = [*["F"] * (not flags.c_contiguous), *["read-only"] * (not flags.writeable)]
            self.table.append((item.nbytes, item.dtype.str, item.shape, *more))
            self.memories.append(pickle.PickleBuffer(item))      # also keeps the array, so that its id stays its own
            self.place[id(item)] = -1 - len(self.place)
        return self.place[id(item)]

    def persistent_id(self, item):
        kind = type(item)
        if kind in PLAIN and not (self.compare and kind in (str, bytes)):
            return None
        if (kind is tuple or kind in FUNCTIONS and item in HELPERS) and id(item) not in self.existing.keys and (
                item is not self.start and item is not self.itself):
            return None
        if self.compare and isinstance(item, (str, bytes)):     # the same bytes for one string and for two equal ones
            return digest(item if isinstance(item, bytes) else item.encode("utf-8", "surrogatepass"))
        if isinstance(item, types.ModuleType):
            return "module", item.__name__
        if is_atom(kind):
            return None
        if not self.compare and kind is not np.ndarray and own_attributes(item):
            raise ValueError(f"Pythia 1.5 cannot save the attributes of an array of the class {type(item).__name__}")
        if kind is Whole:
            if isinstance(item.value, np.ndarray) and (place := self.array(item.value)) is not None:
                return place
            self.itself = item.value
            return None
        if item is self.itself:
            self.itself = None
            return None
        if item is self.start:                # of the values of the saved names
            self.values = True
            return None
        reference = self.existing.reference(item, self.find)
        if reference is not None and not self.compare:
            key = self.existing.key_of(item)
            if key in self.existing.others and key in self.existing.covered:
                reference = None              # written with the object that holds it
            elif self.values and key not in self.existing.covered and self.existing.before[key]:
                if can_put_back(item) and not is_function(item):    # a saved name: its value is written
                    self.todo.setdefault(key)
                elif not is_function(item):
                    reference = None
        if reference is None and self.compare and type(item) in (set, frozenset):
            return "set", sorted(item, key=repr)       # the same order in every process
        if reference is None and not self.compare and type(item) is np.ndarray and item.dtype != object:
            reference = self.existing.view(item)
            if reference is None:
                self.new[id(item)] = item
                if item is self.shared.get(id(owner(item)), item):
                    reference = self.array(item)
        return reference

    def reducer_override(self, item):
        if not self.compare and subclass(item):
            attributes = dict(vars(item)) if isinstance(item, np.ma.MaskedArray) else None      # others are lost in pickle too
            return with_class, (np.asarray(item), type(item), attributes)
        if type(item) in DICT_VIEWS:          # pickle refuses them; written as the dict and the name of the method
            return dict_view, (*DICT_VIEWS[type(item)], viewed(item))
        if type(item) is np.ndarray and item is not (memory := self.shared.get(id(owner(item)), item)):
            place = place_in(memory, item)
            if place is None:
                raise ValueError("Pythia 1.5 cannot save this loop: two of its arrays share memory")
            return view_of, (memory, *place)
        return NotImplemented

    def overlaps(self):
        """The owners of memory that more than one of the new arrays uses."""
        found, reach = {}, []
        for low, high, _, item in sorted((*bounds(a), k, a) for k, a in self.new.items() if a.size):
            reach = [(end, other) for end, other in reach if end > low]
            for _, other in reach:
                if share_memory(item, other):
                    if owner(item) is not owner(other):
                        raise ValueError("Pythia 1.5 cannot save this loop: two of its arrays share memory")
                    found[id(owner(item))] = np.asarray(owner(item))
            reach.append((high, item))
        return found


class Unpickler(pickle.Unpickler):
    def __init__(self, data, existing, arrays, memories):
        super().__init__(data, buffers=memories)
        self.arrays = arrays
        self.existing = existing
        self.objects = list(existing.objects.values())      # in the order of their numbers

    def persistent_load(self, key):
        if isinstance(key, int):
            return self.objects[key] if key >= 0 else self.arrays[-1 - key]
        if key[0] == "module":
            return importlib.import_module(key[1])
        _, number, *place = key
        return view_of(self.objects[number], *place)


def call(values, known=None):
    """What identifies a call: the contents of its arguments when the function starts. At the start of the loop, `known` holds
    the arguments and `values` are all local names. The result is then None if a value can't be read."""
    more = {name: value for name, value in values.items() if not known or name not in known.start}
    existing = Existing(more, known=known)
    if known and None in existing.before.values():
        return None
    before = known.start if known else {}     # a random generator that is not a local name may differ
    return digest(repr([*[(name, d) for name, d in before.items() if name in values], *existing.start.items()]).encode())


NUMPY_RANDOM = "numpy's global random generator"
PYTHON_RANDOM = "Python's random generator"
CALLS = collections.Counter()                 # how often each call was made in this process


def numbered(key):
    """The key of a call, different for the second and later calls that look the same. Without this, a program
    that trains twice would continue its first training from the checkpoint of the second one."""
    CALLS[key] += 1
    return key if CALLS[key] == 1 else digest(key + str(CALLS[key]).encode())


def may_change(value, operation):
    """The method of the object's own class that runs for this operation and may change something, or None.

    The analysis takes it for granted that `x[k]`, `x + y`, `x.rate` or going through `x` leave `x` as it is. That is true
    for arrays, lists and dicts. A class written in Python can do anything there, for example shuffle its data.
    The operation is the name of a method, "." and an attribute, or "operators"."""
    from . import analysis, effects
    kind = type(value)
    if operation == "__iter__" and hasattr(kind, "__next__"):
        return kind.__next__
    if kind.__module__.split(".")[0] in LIBRARIES or isinstance(value, (type, ATOMS)):
        return None
    if (operation in ("special", "operators", "__getitem__", "__contains__") or operation.startswith(".")) and (
            kind.__module__.split(".")[0] in sys.stdlib_module_names - {"__main__"}):
        return None
    if operation.startswith("."):             # reading an attribute runs code only for a property
        name = operation[1:]
        code = effects.property_code(kind, name)
        if not code and name != "*" and inspect.getattr_static(kind, name, None) is None and name not in getattr(value, "__dict__", ()):
            code = [f for f in [inspect.getattr_static(kind, "__getattr__", None)] if isinstance(f, types.FunctionType)]
        return next((f for f in code if (effect := analysis.summary(analysis.unwrap(f), ()))
                     is None or not effects.nothing(effect)), None)
    names = {"operators": effects.OPERATORS, "special": effects.SPECIAL,
             "__iter__": ["__iter__", "__getitem__"]}.get(operation, [operation])
    for name in names:
        found = inspect.getattr_static(kind, name, None)
        found = getattr(found, "__func__", found)
        if isinstance(found, types.FunctionType):
            effect = analysis.summary(analysis.unwrap(found), ())
            if effect is None or not effects.nothing(effect):
                return found
            if operation == "__iter__":
                break
    return None


def everything_inside(value):
    """An object, and all objects in the lists, dicts and Python objects that it holds."""
    seen, todo = {}, [value]
    while todo:
        value = todo.pop()
        if id(value) in seen or isinstance(value, (ATOMS, type, types.ModuleType)):
            continue
        seen[id(value)] = value
        if isinstance(value, dict):
            todo += [*value.keys(), *value.values()]
        elif isinstance(value, (list, tuple, set, frozenset, collections.deque)):
            todo += value
        elif isinstance(value, np.ndarray):
            todo += value.ravel().tolist() if value.dtype == object else []
        elif isinstance(value, functools.partial):
            todo += [value.func, *value.args, *value.keywords.values()]
        elif isinstance(value, types.MethodType):
            todo.append(value.__self__)
        elif type(value) in DICT_VIEWS:
            todo.append(viewed(value))
        elif isinstance(value, types.FunctionType):
            todo += [*(value.__defaults__ or ()), *(value.__kwdefaults__ or {}).values()]
            todo += [cell_contents(cell) for cell in value.__closure__ or ()]
        todo += getattr(value, "__dict__", {}).values() if not isinstance(value, types.FunctionType) else []
    return [*seen.values()]


def changed_by_own_class(checks, values):
    """The objects that the loop may change through their own class, as (name, object), and the global
    random generators that may be used there. This is found out once, before the first update."""
    from . import analysis
    found, generators, inside = {}, set(), {}

    def ask(value, method=None):
        """Python's random generator is saved if this method, or an object that it may use, can reach it."""
        parts = everything_inside(value)
        if any(map(uses_python_random, {method or type(value), *(p if isinstance(p, types.FunctionType) else type(p) for p in parts)})):
            generators.add(PYTHON_RANDOM)

    def note(name, value, method):
        if method is not None:
            found[id(value)] = name, value
            if isinstance(method, types.FunctionType):
                generators.add(NUMPY_RANDOM)
                ask(value, method)

    for place, operation in sorted(checks):
        name, *parts = place.split(".")
        value = values.get(name, UNBOUND)
        for part in parts:                    # a property would run code here, and has its own check
            value = getattr(value, "__dict__", {}).get(part, UNBOUND)
        if operation == "draws":              # does this function use NumPy's global random generator?
            effect = analysis.summary(analysis.unwrap(value), ()) if isinstance(value, types.FunctionType) else None
            if not isinstance(value, np.ufunc) and (effect is None or effect.random or any(c[-1] == "draws" for c in effect.checks)):
                generators.add(NUMPY_RANDOM)
            continue
        if operation == "inside call":        # it was already assumed to change everything that it can reach
            ask(value)
            continue
        if operation.startswith("inside "):
            if name not in inside:
                inside[name] = everything_inside(value)
            methods = {}                      # one question for each class
            for part in inside[name]:
                if (kind := type(part)) not in methods or operation.startswith("inside ."):
                    methods[kind] = may_change(part, operation.removeprefix("inside "))
                note(name, part, methods[kind])
            continue
        if operation.startswith("call"):      # it was already assumed to change everything that it can reach
            method = getattr(type(value), operation.removeprefix("call ") if " " in operation else "__call__", None)
            method = value if isinstance(value, types.FunctionType) else method
            if isinstance(method, types.FunctionType):
                ask(value, method)
            continue
        note(name, value, may_change(value, operation))
    return [*found.values()], sorted(generators)


NO_PYTHON_RANDOM = {"numpy", "scipy", "pandas", "sklearn", "joblib", "threadpoolctl", "matplotlib", *sys.stdlib_module_names} - {"__main__"}


def names_in(code):
    """All names that a function uses, also in the functions inside it, and the modules that it imports."""
    names, imported = {*code.co_names}, {i.argval for i in dis.get_instructions(code) if i.opname == "IMPORT_NAME"}
    for part in code.co_consts:
        if isinstance(part, types.CodeType):
            more, others = names_in(part)
            names, imported = names | more, imported | others
    return names, imported


def uses_python_random(function):
    """True if a function, or a method of a class, may use Python's own random generator: directly, or in what it
    calls by name. NumPy, SciPy, scikit-learn and Python's own library are not searched."""
    if getattr(function, "__self__", None) is random._inst:
        return True
    return reaches_python_random(function if isinstance(function, (type, types.FunctionType)) else
                                 getattr(function, "__func__", type(function)))


@functools.lru_cache(maxsize=None)
def reaches_python_random(function):
    seen, todo = set(), [function]
    while todo:
        found = todo.pop()
        found = getattr(found, "__func__", getattr(found, "fget", getattr(found, "func", found)))
        if found is random or getattr(found, "__self__", None) is random._inst:
            return True
        if not isinstance(found, (type, types.FunctionType)):
            found = type(found)               # an object, which may be called or used by its methods
        if id(found) in seen or (found.__module__ or "").split(".")[0] in NO_PYTHON_RANDOM:
            continue
        seen.add(id(found))
        if isinstance(found, type):
            todo += [f for f in vars(found).values() if hasattr(f, "__get__") and not isinstance(f, type)]
            todo += found.__bases__
            continue
        names, imported = names_in(found.__code__)
        if "random" in imported:
            return True
        todo += [cell_contents(cell) for cell in found.__closure__ or ()]
        todo += [value for value in [getattr(found, "__wrapped__", None)] if value is not None]
        modules = [found.__globals__]
        for scope in modules:                 # `helpers.sample` is looked up in the module `helpers`
            for name in names:
                value = scope.get(name)
                if value is random:
                    return True
                if not isinstance(value, types.ModuleType):
                    todo.append(value)
                elif value.__name__.split(".")[0] not in NO_PYTHON_RANDOM and all(vars(value) is not m for m in modules):
                    modules.append(vars(value))
    return False


class Loader:
    def __init__(self, source_file, place, values, arguments, names, changed=(), last=(), unused=()):
        """`place` names the loop. `values` are all local names, with the result of `call` as `CALL`.
        `names` are saved. `changed` are the names whose object exists before the loop and may be
        changed in it. The names in `last` are needed only after the loop: a `range` loop saves
        them once, at its last update. The names in `unused` are never saved."""
        checks = [part for part in changed if isinstance(part, tuple)]
        changed = [name for name in changed if not isinstance(name, tuple)]
        found, generators = changed_by_own_class(checks, values)
        changed += [name for name in generators if name not in changed]
        self.unused = {name for name in names if name in unused}
        self.last = {name: values.get(name, UNBOUND) for name in {*last, *self.unused}}
        existing = {name: values.get(name, UNBOUND) for name in arguments}
        for name in changed:                  # an object of another kind is written in full every time
            if name not in existing and (can_put_back(values.get(name)) or is_function(values.get(name))):
                existing[name] = values[name]
        existing |= {name: values[name] for name, _ in found if name not in existing}
        if NUMPY_RANDOM in changed:
            existing[NUMPY_RANDOM] = np.random.mtrand._rand
        if PYTHON_RANDOM in changed:
            existing[PYTHON_RANDOM] = random._inst
        self.existing = Existing(existing, [name for name in changed if name in existing], found)
        source = Path(source_file).read_bytes() + place.encode()
        self.calls = digest(source + values.pop(CALL)), digest(source + (call(values, self.existing) or os.urandom(32)))
        key, same_start = map(numbered, self.calls)
        values.clear()
        self.names = names
        root = Path(os.environ.get("PYTHIA_CHECKPOINTS", tempfile.gettempdir()))
        self.file = root / f"pythia15-{key.hex()[:32]}.pickle"
        # The arguments may differ after a restart because one of them is an array without contents yet
        # (`np.empty`). The checkpoint fits too if all local names are equal when the loop starts.
        self.link = root / f"pythia15-{same_start.hex()[:32]}.link"
        if self.link.exists() and not self.file.exists():
            self.file = root / self.link.read_text()
        self.rest = self.existing.rest()
        self.saves = 0
        self.last_size = None
        self.iterator = self.state = None
        if self.file.exists():
            with self.file.open("rb") as file:
                saves, rest = pickle.load(file)
                data = file.read()
            # Objects that the loop does not change are not written. If one of them is different this
            # time, the checkpoint does not fit, and the loop starts from the beginning.
            if self.rest == rest:
                self.saves = saves
                # An iterator over a list that the loop makes longer can be made again only when the list has its
                # saved length. So everything is read once more after the contents were put back.
                for _ in range(1 + bool(self.existing.written)):
                    saved, self.iterator, self.state = self.decode(data)
                    for key, content in zip(self.existing.written, saved):
                        put_back(self.existing.objects[key], content)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, trace):
        if kind is None:
            self.file.unlink(missing_ok=True)
            self.link.unlink(missing_ok=True)
        else:                                 # calling again after an error continues from the checkpoint
            CALLS.subtract(self.calls)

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
        state = tuple(NOT_SAVED if name in self.unused or more and name in self.last else values.get(name, UNBOUND) for name in self.names)
        values.clear()                        # do not keep temporary arrays alive until the next save
        data = self.encode((self.existing.now(), self.iterator, state))
        if self.saves == 0:
            write_atomically(self.link, self.file.name.encode())
        self.saves += 1
        head = pickle.dumps((self.saves, self.rest), protocol=5)
        parts = [head, *(data if isinstance(data, list) else [data])]
        write_atomically(self.file, *parts)
        self.last_size = sum(map(len, parts))

    def encode(self, everything):
        return self.existing.dump(everything, start=everything[-1])

    def decode(self, data):
        return self.existing.load(data)


def write_atomically(path, *parts):
    temporary = f"{path}.tmp"
    with open(temporary, "wb") as handle:
        handle.writelines(parts)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    if os.name == "posix":
        folder = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
