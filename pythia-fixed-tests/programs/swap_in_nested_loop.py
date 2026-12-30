"""Fix 2 saves `rows`, `c` and `d`. The links must be followed before `rows` gets its content back."""


def run(n: int) -> int:
    c = [1]
    d = [2]
    total = 0
    for e in range(3):
        rows = [c, d]
        for i in range(n):  # type: int
            rows[0] = c
            rows[1] = d
            total = total * 3 + c[0] + i
            rows[0] = d
            rows[1] = c
    return total
