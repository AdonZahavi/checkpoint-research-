def advance(thing, *a, **k):
    k["thing"] = thing
    return thing.step(*a)
def visit(things, f, **k):
    return [f(t) for t in things]
