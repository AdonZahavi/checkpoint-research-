"""Case 3 with `continue`: the change is made just before it, on a path that skips the save."""


def run(n: int) -> int:
    """Returns 13 for n = 4."""
    last = 0
    total = 0
    for i in range(n):  # type: int
        if i == 0:
            last = 7
            continue
        total = total + i
    return last + total
