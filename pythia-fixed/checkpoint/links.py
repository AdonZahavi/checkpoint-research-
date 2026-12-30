"""Fixes 2 and 3: saving a variable that the original Pythia does not save, without breaking sharing.

A copy of such a variable can be wrong after a restart. If `b` is a second name for the input `x`,
the restarted program would have two objects where there was one. A restarted program runs again
everything before the loop, so it has every object that existed when the loop started. Such an
object is therefore saved as a link: the variable that leads to it. If the loop may have changed
the object, its content is saved too, and is written back into the object itself. The content of an
input is not saved: the original Pythia never saves inputs, and they can be very large.

Some objects cannot be linked, and a copy may be wrong: for example a slice of a masked array. If such an
object is found, this save contains only what the original Pythia saves. All other variables then have
their values from the start of the loop after a restart, as with the original.
"""

import collections
import gc
import pickle
import sys
import types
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
LIMIT = 1000  # objects inside containers that are listed when a loop starts
DICT_VIEWS = {type(view()): view.__name__ for view in ({}.keys, {}.values, {}.items)}


NOTHING_ADDED = pickle.dumps(None)  # the start of a save without the added variables


class NotSafe(Exception):
    """A copy of an object may not behave like the object."""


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
    return array.obj if isinstance(array, memoryview) else array


def can_be_copied(obj) -> bool:
    """If `obj` itself is not a start object: is a copy as good? Its parts are asked separately."""
    numpy = sys.modules.get("numpy")
    if type(obj) in BUILT_IN or type(obj) in CHANGEABLE or type(obj) in DICT_VIEWS:
        return True
    if isinstance(obj, (type, types.FunctionType, pickle.PickleBuffer, range, slice)):
        return True
    if isinstance(obj, types.BuiltinFunctionType):
        return obj.__self__ is None or isinstance(obj.__self__, types.ModuleType)
    if numpy is None:
        return False
    if is_array(obj):
        source = owner(obj)
        return source is obj or (
            not obj.dtype.hasobject
            and (
                is_array(source)
                or isinstance(source, (bytes, bytearray, pickle.PickleBuffer))
            )
        )
    return isinstance(obj, numpy.dtype) or (
        isinstance(obj, numpy.generic) and not isinstance(obj, numpy.void)
    )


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
        # For each object: a weak reference or the object, the path, and the shape of an array.
        self.found: dict[int, tuple] = {}
        self.arrays: dict[int, list[int]] = {}
        self.inputs: set[int] = set()  # and the owners of their memory
        self.complete = True
        self.room = LIMIT
        # Inputs come first. So what an input reaches gets a path from that input.
        first = [(env[name], (name,)) for name in inputs if name in env]
        others = [(obj, (name,)) for name, obj in env.items() if name not in inputs]
        self.list_objects(first, is_input=True)
        self.list_objects(others, is_input=False)

    def list_objects(self, variables: list, is_input: bool) -> None:
        work = collections.deque(variables)
        while work:
            obj, path = work.popleft()
            if type(obj) in LEAVES or id(obj) in self.found:
                continue
            weak, strong = None, obj
            if type(obj) not in BUILT_IN:
                try:  # A variable that gets a new object must not keep the old one.
                    weak, strong = weakref.ref(obj), None
                except TypeError:
                    pass
            shape = (obj.shape, obj.dtype) if is_array(obj) else None
            self.found[id(obj)] = weak, strong, path, shape
            if is_input:
                self.inputs.add(id(obj))
            if is_array(obj):
                self.arrays.setdefault(id(owner(obj)), []).append(id(obj))
                if is_input:
                    self.inputs.add(id(owner(obj)))
            if type(obj) in (list, tuple) and LEAVES.issuperset(map(type, obj)):
                continue
            for key, part in parts(obj):
                if type(part) in LEAVES:
                    continue
                if not self.room:
                    self.complete = False
                    break
                self.room -= 1
                work.append((part, (*path, key)))

    def get(self, key: int) -> tuple:
        weak, strong, path, _ = self.found.get(key, (None,) * 4)
        return (weak() if weak else strong), path

    def is_reshaped(self, obj) -> bool:
        return is_array(obj) and self.found[id(obj)][3] != (obj.shape, obj.dtype)

    def owns(self, source) -> bool:
        """Is `source`, the owner of some memory, an object from the start or the owner of one?"""
        arrays = (self.get(key)[0] for key in self.arrays.get(id(source), ()))
        return bool(self.path(source)) or any(
            array is not None and owner(array) is source for array in arrays
        )

    def may_have(self, obj) -> bool:
        """May `obj`, which has no path, still be an object from the start or a part of one?"""
        if is_array(obj) and self.owns(owner(obj)):
            return True
        return not self.complete and (
            is_array(obj) or type(obj) in CHANGEABLE or type(obj) in DICT_VIEWS
        )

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
        self.only_safe = False  # for the variables that the original does not save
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
                if not self.start.owns(owner(obj)):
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
            if not can_be_copied(obj):
                if self.only_safe:
                    raise NotSafe(type(obj))
                self.whole[id(obj)] = obj, None
            elif self.only_safe and self.start.may_have(obj):
                raise NotSafe(type(obj))
            return None
        if part is None and self.only_safe and self.start.is_reshaped(obj):
            raise NotSafe(type(obj))
        number = self.paths.setdefault(path, len(self.paths))
        if not self.with_content or (self.only_safe and self.start.is_input(obj)):
            return number, part, None
        new = content(obj)
        if new is None and self.only_safe and type(obj) is not tuple:
            raise NotSafe(type(obj))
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
    original = i, args[:first], iterator
    variables = list(zip(args[first:], added.values()))
    file = Pieces()
    pickler = Pickler(file, start)
    try:
        (pickler if shared else pickle.Pickler(file, protocol=5)).dump(original)
        pickler.only_safe = True
        pickler.find_common_memory(args[first:])
        for flag in (True, False):
            part = [value for value, changed in variables if changed == flag]
            pickler.whole[id(part)] = part, None  # this list itself is new
            pickler.with_content = flag
            pickler.dump(part)
    except Exception:  # NotSafe, or an object that cannot be pickled
        return NOTHING_ADDED + pickle.dumps(original, protocol=5)
    # The paths come first: all of them are followed before any object changes.
    file.insert(0, pickle.dumps(list(pickler.paths), protocol=5))
    return b"".join(file)


def load(
    file, env: dict[str, object], added: dict[str, bool], shared: bool, missing=None
) -> tuple:
    """`missing` is the value of a variable that is not saved and had no value at the start."""
    paths = pickle.load(file)
    if paths is None:
        i, args, iterator = pickle.load(file)
        return i, args + tuple(env.get(name, missing) for name in added), iterator
    found = [follow(path, env) for path in paths]
    # One object reads all parts, or it would not remember the objects of the earlier parts.
    unpickler = Unpickler(file, found)
    i, args, iterator = (unpickler if shared else pickle.Unpickler(file)).load()
    changed = iter(unpickler.load())
    others = iter(unpickler.load())
    values = (next(changed if flag else others) for flag in added.values())
    return i, args + tuple(values), iterator
