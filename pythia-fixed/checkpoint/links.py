"""Fixes 2 and 3: saving a variable that the original Pythia does not save, without breaking sharing.

A copy of such a variable can be wrong after a restart. If `b` is a second name for the input `x`,
the restarted program would have two objects where there was one. A restarted program runs again
everything before the loop, so it has every object that existed when the loop started. Such an
object is therefore saved as a link: the variable that leads to it. If the loop may have changed
the object, its content is saved too, and is written back into the object itself. The content of an
input is not saved: the original Pythia never saves inputs, and they can be very large.

A variable that cannot be saved is left out. After a restart it has its value from the start of the
loop, as with the original Pythia.
"""

import collections
import gc
import pickle
import sys
import typing
import weakref

type Path = tuple
type Link = tuple

LEAVES = frozenset((int, float, complex, bool, str, bytes, type(None)))
BUILT_IN = frozenset(
    (list, dict, tuple, set, frozenset, bytearray)
)  # no weak references


CHANGEABLE = frozenset(
    (list, bytearray, collections.deque, set, dict)
    + (collections.defaultdict, collections.OrderedDict, collections.Counter)
)
DICT_VIEWS = {type(view()): view.__name__ for view in ({}.keys, {}.values, {}.items)}


def is_array(obj) -> bool:
    numpy = sys.modules.get("numpy")
    return numpy is not None and type(obj) in (
        numpy.ndarray,
        numpy.memmap,
        numpy.matrix,
    )


def owner(array):
    """The object that owns the memory. Arrays without an own buffer lead to it by `base`."""
    while getattr(array, "base", None) is not None:
        array = array.base
    return array


def reach(shape: tuple, strides: tuple, dtype) -> int:
    """The number of bytes from the first element to the end of the last one in memory."""
    return dtype.itemsize + sum((n - 1) * s for n, s in zip(shape, strides) if s > 0)


def span(array) -> tuple[int, int]:
    """The addresses of the first byte, and of the byte after the last one."""
    first = array.__array_interface__["data"][0]
    back = sum((n - 1) * s for n, s in zip(array.shape, array.strides) if s < 0)
    return first + back, first + reach(array.shape, array.strides, array.dtype)


class Memory:
    """A part of the memory of an array, for `numpy.asarray`."""

    def __init__(self, array, low, shape, strides=None, typestr="|u1") -> None:
        self.base = array
        self.__array_interface__ = {
            "version": 3,
            "typestr": typestr,
            "shape": shape,
            "strides": strides,
            "data": (low, not array.flags.writeable),
        }


def place(array, low: int) -> tuple:
    """How `array` lies in a memory that starts at address `low`."""
    first = array.__array_interface__["data"][0] - low
    kind = None if type(array).__name__ == "ndarray" else type(array)
    return first, array.shape, array.strides, array.dtype, kind


def array_at(array, low: int, place: tuple):
    """The array that lies at `place` in the memory of `array`."""
    numpy = sys.modules["numpy"]
    first, shape, strides, dtype, kind = place
    if dtype.hasobject:
        part = numpy.asarray(Memory(array, low + first, shape, strides, "|O"))
    else:
        memory = numpy.asarray(
            Memory(array, low, (first + reach(shape, strides, dtype),))
        )
        part = numpy.ndarray(shape, dtype, memory, first, strides)
    return part if kind is None else part.view(kind)


def view_of(name: str, mapping: dict):
    return getattr(mapping, name)()


def parts(obj) -> typing.Iterable[tuple]:
    """The objects directly inside a container, each with its index or key."""
    if isinstance(obj, (list, tuple, collections.deque)):
        return enumerate(obj)
    if isinstance(obj, dict):
        return obj.items()
    if is_array(obj) and obj.dtype == object:
        return enumerate(obj.flat)
    return ()


def content(obj):
    """A new object with the content of `obj`; None if `overwrite` can't write it back."""
    if type(obj) in CHANGEABLE:
        return obj.copy()
    if is_array(obj) and obj.flags.writeable:
        return obj.view()
    return None


def overwrite(obj, new) -> bool:
    """Gives `obj` the content `new`."""
    if type(obj) is not type(new):
        return False
    if type(obj) in (list, bytearray):
        obj[:] = new
    elif type(obj) is collections.deque:
        obj.clear()
        obj.extend(new)
    elif type(obj) in CHANGEABLE:
        obj.clear()
        obj.update(new)
    elif is_array(obj) and (obj.shape, obj.dtype) == (new.shape, new.dtype):
        obj[...] = new
    else:
        return False
    return True


class StartObjects:
    """The objects that exist when the loop starts, and a path to each of them."""

    def __init__(
        self, env: dict[str, object], inputs: typing.Collection[str] = ()
    ) -> None:
        """`inputs`: the parameters of the function that it never assigns."""
        self.found: dict[int, tuple] = (
            {}
        )  # a weak reference or the object, and the path
        self.arrays: dict[int, list[int]] = {}
        self.inputs: set[int] = set()  # and the owners of their memory
        # The last one is taken first. So what an input reaches gets a path from that input.
        work = [(obj, (name,)) for name, obj in env.items() if name not in inputs]
        work += [(obj, (name,)) for name, obj in env.items() if name in inputs]
        while work:
            obj, path = work.pop()
            if type(obj) in LEAVES or id(obj) in self.found:
                continue
            weak, strong = None, obj
            if type(obj) not in BUILT_IN:
                try:  # A variable that gets a new object must not keep the old one.
                    weak, strong = weakref.ref(obj), None
                except TypeError:
                    pass
            self.found[id(obj)] = weak, strong, path
            if path[0] in inputs:
                self.inputs.add(id(obj))
            if is_array(obj):
                self.arrays.setdefault(id(owner(obj)), []).append(id(obj))
                if path[0] in inputs:
                    self.inputs.add(id(owner(obj)))
            work += [
                (part, (*path, key))
                for key, part in parts(obj)
                if type(part) not in LEAVES
            ]

    def get(self, key: int) -> tuple:
        weak, strong, path = self.found.get(key, (None, None, None))
        return (weak() if weak else strong), path

    def path(self, obj) -> typing.Optional[Path]:
        known, path = self.get(id(obj))
        return path if known is obj else None

    def is_input(self, obj) -> bool:
        """For an object that has a path, or an array that is a part of one."""
        return id(obj) in self.inputs or (
            is_array(obj) and id(owner(obj)) in self.inputs
        )

    def view(self, obj) -> typing.Optional[Link]:
        """If array `obj` is a part of an array from the start: where it lies there."""
        if not obj.size or (obj.dtype.hasobject and obj.dtype != object):
            return None
        low, high = span(obj)
        for key in self.arrays.get(id(owner(obj)), ()):
            whole, path = self.get(key)
            if whole is None or not whole.size:
                continue
            first, last = span(whole)
            if first <= low and high <= last:
                return path, place(obj, first)
        return None


class Pickler(pickle.Pickler):
    def __init__(self, file, start: StartObjects) -> None:
        super().__init__(file, protocol=5)
        self.start = start
        self.with_content = True
        self.with_inputs = True  # also the content of inputs
        self.whole: dict[int, object] = {}  # content is saved, or the object is copied
        self.paths: dict[Path, int] = {}
        self.common: dict[int, list] = {}

    def find_common_memory(self, variables: list) -> None:
        """New arrays among `variables` that lie in the same memory are saved together."""
        numpy = sys.modules.get("numpy")
        if numpy is None or all(
            type(obj) in LEAVES or (is_array(obj) and obj.base is None)
            for obj in variables
        ):
            return  # the usual case
        groups: dict[int, dict[int, object]] = {}
        seen, work = set(), list(variables)
        while work:
            obj = work.pop()
            if type(obj) in LEAVES or id(obj) in seen or self.start.path(obj):
                continue
            seen.add(id(obj))
            if is_array(obj) and obj.size and not obj.dtype.hasobject:
                if id(owner(obj)) not in self.start.arrays:
                    groups.setdefault(id(owner(obj)), {})[id(obj)] = obj
            work += [part for _, part in parts(obj)]
        for key, arrays in groups.items():
            if len(arrays) > 1:
                low = min(span(array)[0] for array in arrays.values())
                high = max(span(array)[1] for array in arrays.values())
                memory = Memory(next(iter(arrays.values())), low, (high - low,))
                memory = numpy.array(memory)
                group = [len(self.common), low, memory]
                self.common.update((id(array), group) for array in arrays.values())

    def persistent_id(self, obj) -> typing.Optional[Link]:
        if type(obj) in LEAVES or id(obj) in self.whole:
            return self.whole[id(obj)][1] if id(obj) in self.whole else None
        if id(obj) in self.common:
            number, low, memory = group = self.common[id(obj)]
            group[2] = None  # the bytes are saved once
            self.whole[id(memory)] = memory, None
            return None, number, place(obj, low), memory
        path, part = self.start.path(obj), None
        if path is None and is_array(obj):
            path, part = self.start.view(obj) or (None, None)
        if path is None:
            return None
        number = self.paths.setdefault(path, len(self.paths))
        if not self.with_content or (not self.with_inputs and self.start.is_input(obj)):
            return number, part, None
        new = content(obj)
        # From now on: a link without the content, or the copy that the pickler remembers.
        self.whole[id(obj)] = obj, None if new is None else (number, part, None)
        if new is None:
            return None
        self.whole[id(new)] = new, None
        return number, part, new

    def reducer_override(self, obj):
        if type(obj) in DICT_VIEWS:
            [mapping] = gc.get_referents(obj)
            return view_of, (DICT_VIEWS[type(obj)], mapping)
        return NotImplemented


class Unpickler(pickle.Unpickler):
    def __init__(self, file, found: list) -> None:
        super().__init__(file)
        self.found = found
        self.common: dict[int, object] = {}

    def persistent_load(self, link: Link):
        if link[0] is None:
            _, number, where, memory = link
            memory = self.common.setdefault(number, memory)
            return array_at(memory, span(memory)[0], where)
        number, part, new = link
        obj = self.found[number]
        if part is not None:
            obj = array_at(obj, span(obj)[0], part)
        return obj if new is None or overwrite(obj, new) else new


def follow(path: Path, env: dict[str, object]):
    name, *keys = path
    obj = env[name]
    for key in keys:
        obj = obj.flat[key] if is_array(obj) else obj[key]
    return obj


class Pieces(list):
    """A file in memory that does not copy large arrays while it grows."""

    write = list.append


def dumps(
    start: StartObjects,
    i: int,
    args: tuple,
    iterator,
    added: dict[str, bool],
    shared: bool,
) -> bytes:
    """`added`: the names of the last variables in `args`, and if the loop may change their
    content. `shared`: they may share an object with the others. If not, the others are saved
    exactly as the original Pythia does."""

    first = len(args) - len(added)
    variables = dict(zip(added, args[first:]))

    def save(names: typing.Collection[str], with_others: bool = True) -> bytes:
        file = Pieces()
        pickler = Pickler(file, start)
        if with_others:
            (pickler if shared else pickle.Pickler(file, protocol=5)).dump(
                (i, args[:first], iterator)
            )
        pickler.with_inputs = False
        pickler.find_common_memory([variables[x] for x in names])
        changed = [variables[x] for x in names if added[x]]
        others = [variables[x] for x in names if not added[x]]
        left_out = [n for n, x in enumerate(added) if x not in names]
        pickler.dump(changed)
        pickler.with_content = False
        pickler.dump(others)
        # The paths come first: all of them are followed before any object changes.
        file.insert(0, pickle.dumps((left_out, *pickler.paths), protocol=5))
        return b"".join(file)

    def can_be_saved(name: str) -> bool:
        try:
            save([name], with_others=False)
        except Exception:
            return False
        return True

    try:
        return save(variables)
    except Exception:
        return save([name for name in variables if can_be_saved(name)])


def load(
    file, env: dict[str, object], added: dict[str, bool], shared: bool, missing=None
) -> tuple:
    """`missing` is the value of a variable that was left out and had no value at the start."""
    left_out, *paths = pickle.load(file)
    found = [follow(path, env) for path in paths]
    # One object reads all parts, or it would not remember the objects of the earlier parts.
    unpickler = Unpickler(file, found)
    i, args, iterator = (unpickler if shared else pickle.Unpickler(file)).load()
    changed = iter(unpickler.load())
    others = iter(unpickler.load())
    values = (
        env.get(name, missing) if n in left_out else next(changed if flag else others)
        for n, (name, flag) in enumerate(added.items())
    )
    return i, args + tuple(values), iterator
