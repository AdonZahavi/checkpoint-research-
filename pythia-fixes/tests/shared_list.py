"""Two names for one list. The loop rebinds only `b`; `a` is changed after the loop."""


def run(n: int) -> list[int]:
    """Returns [7]: the write through `a` must be visible through `b`."""
    a = [0]
    b = a
    for i in range(n):  # type: int
        b = a
    a[0] = 7
    return b
