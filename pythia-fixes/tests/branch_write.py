"""The loop body ends in an if/else, so two different blocks jump back to the loop head.
Only the first one writes `last`."""


def run(n: int) -> int:
    """Returns 7 for n >= 1."""
    last = 0
    for i in range(n):  # type: int
        if i == 0:
            last = 7
        else:
            t = i + 1
    return last
