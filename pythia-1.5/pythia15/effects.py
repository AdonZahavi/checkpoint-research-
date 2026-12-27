"""What library code may do to the objects it receives.

An Effect says which arguments a call may change and which arguments its result may share memory
with. Everything not listed here is UNKNOWN: it may change every argument and return any of them.
A missing entry therefore makes checkpoints larger. A wrong entry can make recovery wrong.
"""
from dataclasses import dataclass, replace
import functools
import inspect
from pathlib import Path
import re
import sys

import numpy as np


@dataclass(frozen=True)
class Effect:
    changes: frozenset = frozenset()   # positions, or parameter names, of arguments it may change
    shares: frozenset | None = None    # arguments the result may share with. None: any of them
    holds: bool = False                # the result is a new container that holds its arguments
    overwrites: frozenset = frozenset()   # changed arguments whose old contents are never read
    random: bool = False               # it may use NumPy's global random generator
    plain: bool = False                # the result can never be changed (a number, text, a module)


FRESH = Effect(shares=frozenset())
PLAIN = Effect(shares=frozenset(), plain=True)
SHARES = Effect()
HOLDS = Effect(shares=frozenset(), holds=True)


def changes(*arguments, shares=(), overwrites=()):
    return Effect(frozenset(arguments), None if shares is None else frozenset(shares), overwrites=frozenset(overwrites))


BUILTINS = {
    **dict.fromkeys("bool callable complex float format hasattr hash id int isinstance issubclass len "
                    "ord chr print range repr slice str type".split(), PLAIN),
    **dict.fromkeys("abs all any divmod pow round".split(), FRESH),
    **dict.fromkeys("enumerate zip list tuple dict set frozenset sorted reversed filter map".split(), HOLDS),
    **dict.fromkeys("min max sum getattr iter".split(), SHARES),
    "next": changes(0, shares=None),       # moves the iterator, not the objects it gives (see Function.apply)
}

# Modules whose functions leave their arguments alone, except for `out=`, `overwrite_...=True`,
# the extra positional arguments of a ufunc, and the functions listed next.
PURE_MODULES = ("numpy", "scipy", "math", "time", "warnings", "_warnings", "copy")
CHANGES_FIRST = {"fill_diagonal", "put", "place", "copyto", "putmask", "put_along_axis", "shuffle"}
# Their result never shares memory with an argument. Other functions of these modules might.
NEW_RESULT = set(
    "zeros ones empty full zeros_like ones_like empty_like full_like eye identity arange linspace array copy "
    "dot matmul inner outer sum mean std var median average prod cumsum max min amax amin argmax argmin argsort "
    "sort partition argpartition unique where nonzero flatnonzero concatenate vstack hstack column_stack stack "
    "append setdiff1d searchsorted bincount allclose array_equal isclose any all count_nonzero percentile clip "
    "round tile repeat finfo iinfo errstate norm inv pinv pinvh det slogdet eig eigh eigvals eigvalsh svd "
    "solve lstsq cholesky multi_dot issparse logsumexp time sleep warn perf_counter deepcopy cdist pdist".split())

# These always return an array of numbers (unless dtype=object), which can't contain other objects.
MAKES_ARRAY = {"zeros", "ones", "empty", "zeros_like", "ones_like", "empty_like", "eye", "identity", "arange", "linspace"}

# Methods are recognised by name, because the type of the object is not known.
# The number is the position of `out`, for array methods that have one.
PURE_METHODS = {
    **dict.fromkeys("copy flatten tolist item tobytes nonzero argsort dot searchsorted repeat round "
                    "toarray todense format join startswith endswith lower upper strip split "
                    "replace index count".split(), (FRESH, None)),
    **{name: (FRESH, position) for name, position in
       dict(sum=2, mean=2, std=2, var=2, prod=2, cumsum=2, max=1, min=1, argmax=1, argmin=1,
            any=1, all=1, clip=2).items()},
    **dict.fromkeys("reshape ravel transpose squeeze view astype diagonal swapaxes get keys values "
                    "items tocsr tocsc tocoo".split(), (SHARES, None)),
}
ADDING_METHODS = {"append", "extend", "insert", "add", "update"}   # change the object, keep the arguments
# These change the object, leave the arguments alone, and may return something the object held.
REMOVING_METHODS = {"pop", "popitem", "remove", "discard", "clear", "intersection_update", "difference_update"}
# Methods of a random generator. They change the generator they belong to, not the global one.
GENERATOR_METHODS = {name for kind in (np.random.RandomState, np.random.Generator)
                     for name in dir(kind) if not name.startswith("_")}
PLAIN_ATTRIBUTES = {"shape", "size", "ndim", "dtype", "nnz", "itemsize", "nbytes"}

# scikit-learn 1.5.0 functions, read by hand. All but the last two are compiled (.pyx files).
_BOUNDS = changes(3, 4, 5, "labels", "upper_bounds", "lower_bounds")
_ELKAN = changes(3, 4, 7, 8, 9, 10, "centers_new", "weight_in_clusters", "upper_bounds", "lower_bounds",
                 "labels", "center_shift", overwrites=(3, 4, 10))
_LLOYD = changes(3, 4, 5, 6, "centers_new", "weight_in_clusters", "labels", "center_shift",
                 overwrites=(3, 4, 5, 6))
SCIKIT_LEARN = {
    ("sklearn.cluster._k_means_elkan", "init_bounds_dense"): _BOUNDS,
    ("sklearn.cluster._k_means_elkan", "init_bounds_sparse"): _BOUNDS,
    ("sklearn.cluster._k_means_elkan", "elkan_iter_chunked_dense"): _ELKAN,
    ("sklearn.cluster._k_means_elkan", "elkan_iter_chunked_sparse"): _ELKAN,
    ("sklearn.cluster._k_means_lloyd", "lloyd_iter_chunked_dense"): _LLOYD,
    ("sklearn.cluster._k_means_lloyd", "lloyd_iter_chunked_sparse"): _LLOYD,
    ("sklearn.cluster._k_means_common", "_inertia_dense"): FRESH,
    ("sklearn.cluster._k_means_common", "_inertia_sparse"): FRESH,
    ("sklearn.cluster._k_means_common", "_is_same_clustering"): FRESH,
    ("sklearn.decomposition._cdnmf_fast", "_update_cdnmf_fast"): changes(0),
    ("sklearn.linear_model._cd_fast", "enet_coordinate_descent_gram"): changes(0, "w", shares=(0, "w")),
    ("sklearn.utils._array_api", "get_namespace"): PLAIN,
    ("sklearn.utils._array_api", "device"): PLAIN,
}


def known_effect(function, keywords):
    """The effect of a function object, or None if it is not described here."""
    name = getattr(function, "__name__", "")
    module = getattr(function, "__module__", None) or ""
    if isinstance(function, np.ufunc):
        outputs = frozenset(range(function.nin, function.nargs)) | {"out"}
        return Effect(outputs, outputs, overwrites=frozenset() if "where" in keywords else outputs)
    if module == "builtins":
        if isinstance(function, type) and issubclass(function, BaseException):
            return HOLDS
        return BUILTINS.get(name)
    if (module, name) in SCIKIT_LEARN:
        effect = SCIKIT_LEARN[module, name]
        # With update_centers=False these functions leave the center arrays as they are.
        return replace(effect, overwrites=frozenset()) if "update_centers" in keywords else effect
    if isinstance(function, type) and issubclass(function, BaseException):
        return HOLDS
    if module == "collections" and name in ("Counter", "deque", "OrderedDict", "defaultdict"):
        return HOLDS
    if module == "functools" and name == "partial":
        return HOLDS
    if module.split(".")[0] in PURE_MODULES:
        if name in ("errstate", "warn", "finfo", "iinfo"):
            return FRESH
        changed = {"out", "output"} | {k for k in keywords if k.startswith("overwrite_") and keywords[k]}
        if any(k.startswith("overwrite_") for k in changed):
            return None
        if name in CHANGES_FIRST:
            changed.add(0)
        # `out` is the only positional output of the NumPy functions that are not ufuncs.
        position = _out_position(function)
        if position is not None:
            changed.add(position)
        new = name in NEW_RESULT
        return Effect(frozenset(changed), frozenset(changed) if new else None)
    return None


NUMBER = re.compile(r"(unsigned )?(int|long|float|double|bint|bool|str|size_t|Py_ssize_t|SIZE_t|DTYPE_t|floating|Y_DTYPE_C|"
                    r"(np\.|cnp\.)?\w*(int|uint|float|intp)\d*_t)( \w+)?( not None)?")


@functools.lru_cache(maxsize=None)
def declared_effect(function):
    """What the source of a compiled (Cython) function declares: it can't change a `const` array or a number.
    None if the library doesn't come with this source."""
    module = sys.modules.get(getattr(function, "__module__", None) or "")
    if not getattr(module, "__file__", None):
        return None
    path = Path(module.__file__).with_name(module.__name__.split(".")[-1] + ".pyx")
    if not path.exists():
        return None
    text = re.sub(r"#.*", "", path.read_text(encoding="utf-8"))
    found = re.findall(rf"^(?:cp)?def (?:[\w.\[\]:, ]+ )?{function.__name__}\(([^()]*(?:\([^()]*\)[^()]*)*)\)", text, re.M)
    if len(found) != 1:
        return None
    parts, depth = [""], 0
    for letter in found[0]:
        depth += (letter in "[(") - (letter in "])")
        if letter == "," and not depth:
            parts.append("")
        else:
            parts[-1] += letter
    changed = set()
    for position, part in enumerate(p for p in (" ".join(p.split("=")[0].split()) for p in parts) if p):
        if not part.startswith("const ") and not NUMBER.fullmatch(part):
            changed |= {position, part.removesuffix(" not None").split()[-1]}
    return Effect(frozenset(changed), None, random="random" in text)


def _out_position(function):
    try:
        names = list(inspect.signature(function).parameters)
    except (TypeError, ValueError):
        return 2 if getattr(function, "__name__", "") == "dot" else None
    return next((names.index(name) for name in ("out", "output") if name in names), None)
