"""Fix 3 now saves `b`. `a` is the same list, so it must be saved with it."""


def run(n: int) -> list[int]:
    """Returns [7]: the write through `a` must be visible through `b`."""
    a = [0]
    b = [1]
    for i in range(n):  # type: int
        if i == 0:
            b = a
        else:
            t = i + 1
    a[0] = 7
    return b
