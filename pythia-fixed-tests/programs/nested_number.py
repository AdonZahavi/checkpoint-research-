"""Case 2, smallest form: the marked loop is inside another loop, and `p` is not saved."""


def run(rounds: int, updates: int) -> int:
    """Returns 60 for 2 rounds of 4 updates."""
    total = 0
    for r in range(rounds):
        p = 1
        for i in range(updates):  # type: int
            p = p * 2
            total = total + p
    return total
