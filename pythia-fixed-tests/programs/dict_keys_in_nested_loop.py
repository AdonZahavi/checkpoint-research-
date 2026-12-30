"""Fix 2 saves `ks`. The keys of a dict cannot be pickled directly."""


def run(n: int) -> int:
    d = {1: 2, 3: 4}
    total = 0
    for e in range(3):
        ks = d.keys()
        for i in range(n):  # type: int
            for k in ks:
                total += k + i
            ks = d.keys()
    return total
