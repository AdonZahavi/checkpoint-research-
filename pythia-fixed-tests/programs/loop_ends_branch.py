"""Not one of the three cases: an ordinary loop is the last statement of an `if` branch, and the
`else` leaves the marked loop. The original's reader of the bytecode then gives two instructions the
same label, and one of them is lost."""


def rest(x: int, n: int) -> int:
    return x % n


def run(updates: int) -> int:
    a = 1
    b = 2
    d = 4
    for i in range(updates):  # type: int
        if rest(d + i, 7) != 6:
            for j in range(2):
                d = b
        else:
            a = rest(a * 3 + d + i, 1009)
            break
        b = rest(a * 3 + b + d + i, 1009)
    return b
