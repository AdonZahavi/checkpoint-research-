"""Fix 3 saves `rows`, `c` and `d`. The links must be followed before `rows` gets its content back."""


def run(n: int) -> int:
    c = [1]
    d = [2]
    rows = [c, d]
    total = 0
    for i in range(n):  # type: int
        rows[0] = c
        rows[1] = d
        total = total * 3 + c[0] + i
        if (i // 2) * 2 == i:
            c = rows[0]
            total = total + 1
            continue
        rows[0] = d
        rows[1] = c
    return total
