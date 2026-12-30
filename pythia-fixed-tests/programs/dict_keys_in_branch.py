"""Fix 3 saves `ks`. The keys of a dict cannot be pickled directly."""


def run(n: int) -> int:
    d = {1: 2, 3: 4}
    ks = d.keys()
    total = 0
    for i in range(n):  # type: int
        for k in ks:
            total += k
        if (i // 2) * 2 == i:
            ks = d.keys()
        else:
            total += 1
    return total
