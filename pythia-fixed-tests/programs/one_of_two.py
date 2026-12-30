"""The keys of an OrderedDict cannot be saved. Then `m` must not be saved either."""
from collections import OrderedDict


def run(a: dict[int, int], b: dict[int, int], n: int) -> int:
    t = 0
    for r in range(2):
        ks = a.keys()
        m = [1]
        for i in range(n):  # type: int
            for k in ks:
                t = t * 3 + k * m[0]
            ks = b.keys()
            m = [2]
    return t
