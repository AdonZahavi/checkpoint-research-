"""Fixes 2 and 3: saving a variable that the original Pythia does not save, without breaking sharing.

A copy of such a variable can be wrong after a restart. If `b` is a second name for the input `x`,
the restarted program would have two objects where there was one. A restarted program runs again
everything before the loop, so it has every object that existed when the loop started. Such an
object is therefore saved as a link: the variable that leads to it. If the loop may have changed
the object, its content is saved too, and is written back into the object itself. The content of an
input is not saved: the original Pythia never saves inputs, and they can be very large.
"""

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


def is_array(obj) -> bool:
    numpy = sys.modules.get("numpy")
    return numpy is not None and type(obj) is numpy.ndarray


def owner(array):
    while is_array(array.base):
        array = array.base
    return array if array.base is None else array.base


def address(array) -> int:
    return array.__array_interface__["data"][0]


def parts(obj) -> typing.Iterable[tuple]:
    """The objects directly inside a container, each with its index or key."""
    if type(obj) in (list, tuple):
        return enumerate(obj)
    if type(obj) is dict:
        return obj.items()
    if is_array(obj) and obj.dtype == object:
        return enumerate(obj.flat)
    return ()


def content(obj):
    """A new object with the content of `obj`; None if `overwrite` can't write it back."""
    if type(obj) in (list, dict, set, bytearray):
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
    elif type(obj) in (dict, set):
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
        if obj.base is None or not obj.size or obj.dtype.hasobject:
            return None
        for key in self.arrays.get(id(owner(obj)), ()):
            whole, path = self.get(key)
            if whole is None or not (
                whole.flags.c_contiguous or whole.flags.f_contiguous
            ):
                continue
            first = address(obj) - address(whole)
            steps = [(n - 1) * s for n, s in zip(obj.shape, obj.strides)]
            low = first + sum(s for s in steps if s < 0)
            high = first + sum(s for s in steps if s > 0) + obj.itemsize
            if 0 <= low and high <= whole.nbytes:
                return path, (first, obj.shape, obj.strides, obj.dtype)
        return None


class Pickler(pickle.Pickler):
    def __init__(self, file, start: StartObjects) -> None:
        super().__init__(file, protocol=5)
        self.start = start
        self.with_content = True
        self.with_inputs = True  # also the content of inputs
        self.whole: dict[int, object] = {}  # content is saved, or the object is copied

    def persistent_id(self, obj) -> typing.Optional[Link]:
        if type(obj) in LEAVES or id(obj) in self.whole:
            return self.whole[id(obj)][1] if id(obj) in self.whole else None
        path, part = self.start.path(obj), None
        if path is None and is_array(obj):
            path, part = self.start.view(obj) or (None, None)
        if path is None:
            return None
        if not self.with_content or (not self.with_inputs and self.start.is_input(obj)):
            return path, part, None
        new = content(obj)
        # From now on: a link without the content, or the copy that the pickler remembers.
        self.whole[id(obj)] = obj, None if new is None else (path, part, None)
        if new is None:
            return None
        self.whole[id(new)] = new, None
        return path, part, new


class Unpickler(pickle.Unpickler):
    def __init__(self, file, env: dict[str, object]) -> None:
        super().__init__(file)
        self.env = env

    def persistent_load(self, link: Link):
        (name, *keys), part, new = link
        obj = self.env[name]
        for key in keys:
            obj = obj.flat[key] if is_array(obj) else obj[key]
        if part is not None:
            first, shape, strides, dtype = part
            obj = sys.modules["numpy"].ndarray(
                shape, dtype, obj.ravel(order="K").view("u1"), first, strides
            )
        return obj if new is None or overwrite(obj, new) else new


class Pieces(list):
    """A file in memory that does not copy large arrays while it grows."""

    write = list.append


def dumps(
    start: StartObjects, i: int, args: tuple, iterator, added: tuple, shared: bool
) -> bytes:
    """`added` says for each of the last variables in `args` if the loop may change its content.
    `shared`: these variables may share an object with the others. If not, the others are saved
    exactly as the original Pythia does."""
    first = len(args) - len(added)
    file = Pieces()
    pickler = Pickler(file, start)
    (pickler if shared else pickle.Pickler(file, protocol=5)).dump(
        (i, args[:first], iterator)
    )
    pickler.with_inputs = False
    pickler.dump([arg for arg, changed in zip(args[first:], added) if changed])
    pickler.with_content = False
    pickler.dump([arg for arg, changed in zip(args[first:], added) if not changed])
    return b"".join(file)


def load(file, env: dict[str, object], added: tuple, shared: bool) -> tuple:
    # One object reads all parts, or it would not remember the objects of the earlier parts.
    unpickler = Unpickler(file, env)
    i, args, iterator = (unpickler if shared else pickle.Unpickler(file)).load()
    contents = iter(unpickler.load())
    links = iter(unpickler.load())
    args += tuple(next(contents if changed else links) for changed in added)
    return i, args, iterator
