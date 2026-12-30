"""Case 1 with a loop over a list instead of a range."""


def run(items: list[int]) -> int:
    """The last item, doubled, plus the sum."""
    total = 0
    last = 0
    for x in items:  # type: int
        last = x * 2
        total = total + last
    return last * 1000 + total
