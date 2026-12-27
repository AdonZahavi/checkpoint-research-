"""Choose what to save at the end of every update of one marked loop.

The rule is Pythia's: save a local name if the loop may change it and it is still needed.

  needed   liveness, computed on the bytecode at the loop head. The head leads both to the next
           update and to the code after the loop, so results that are only returned are included.
  changed  the name gets a new value in the loop, or an object it can reach may be changed there.

Unlike Pythia, nothing is rejected because its type is unknown. An unknown call is assumed to
change everything it receives (see effects.py). Python functions called by the loop are read too.

Assumptions: two different arguments of the function do not share memory; code before the loop
gives the same values when it runs again; global variables are not training state.
"""
import ast
from dataclasses import dataclass, field
import dis
import functools
import importlib
import inspect
import textwrap
import types

import numpy as np

from . import effects
from .effects import Effect
from .persist import NUMPY_RANDOM

NOTHING = frozenset()
GLOBAL_RANDOM = np.random.mtrand._rand
IMMUTABLE = (int, float, complex, str, bytes, bool, type(None), type, types.ModuleType,
             types.FunctionType, types.BuiltinFunctionType)


class Unsupported(Exception):
    pass


# ---------------------------------------------------------------- which names are still needed

STORES = {"STORE_FAST", "DELETE_FAST"}
LOADS = {"LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_AND_CLEAR", "LOAD_DEREF", "LOAD_CLOSURE",
         "LOAD_FROM_DICT_OR_DEREF"}
STOPS = {"RETURN_VALUE", "RETURN_CONST", "RAISE_VARARGS", "RERAISE", "JUMP_FORWARD", "JUMP_BACKWARD",
         "JUMP_BACKWARD_NO_INTERRUPT"}


@dataclass(frozen=True)
class Flow:
    """The instructions of a function, which one can follow which, and the place of the loop head."""
    instructions: list
    following: list
    head: int

    def stored_for_next_update(self):
        """Names that get a value in the loop on some path that comes back to the loop head."""
        reaches, before = {self.head}, 0
        while before != len(reaches):
            before = len(reaches)
            reaches |= {k for k, after in enumerate(self.following) if after & reaches}
        inside, todo = set(), [self.head + 1]
        while todo:                           # what can run before the head is reached again
            k = todo.pop()
            if k not in inside and k != self.head and k in reaches:
                inside.add(k)
                todo.extend(self.following[k])
        return {self.instructions[k].argval for k in inside
                if self.instructions[k].opname in (*STORES, "STORE_DEREF", "DELETE_DEREF")}


def flow(code, loop):
    listing = dis.Bytecode(code)
    instructions = list(listing)
    position = {instruction.offset: k for k, instruction in enumerate(instructions)}
    following = []
    for k, instruction in enumerate(instructions):
        after = set() if instruction.opname in STOPS else {k + 1}
        if instruction.opcode in dis.hasjrel or instruction.opcode in dis.hasjabs:
            after.add(position[instruction.argval])
        for entry in listing.exception_entries:
            if entry.start <= instruction.offset < entry.end:
                after.add(position[entry.target])
        following.append(after)
    heads = [k for k, i in enumerate(instructions) if i.opname == "FOR_ITER"
             and (i.positions.lineno, i.positions.col_offset) == (loop.lineno, loop.col_offset)]
    if len(heads) != 1:
        raise Unsupported(f"found {len(heads)} loop heads in the bytecode")
    return Flow(instructions, following, heads[0])


def needed_at_head(code, loop, overwritten=NOTHING, body_only=False):
    """Local names whose value at the loop head may be read later, on any path.

    `overwritten` holds source positions where a name is only used to replace all its contents.
    With `body_only`, the way out of the loop when no updates are left is ignored."""
    found = flow(code, loop)
    instructions, following = found.instructions, found.following
    live = [frozenset()] * (len(instructions) + 1)
    changed = True
    while changed:
        changed = False
        for k in reversed(range(len(instructions))):
            name, argument = instructions[k].opname, instructions[k].argval
            now = frozenset().union(*(live[j] for j in following[k]))
            place = instructions[k].positions
            if name in STORES or (name == "LOAD_FAST" and (place.lineno, place.col_offset) in overwritten):
                now -= {argument}
            elif name in LOADS:
                now |= {argument}
            if now != live[k]:
                live[k], changed = now, True
    return live[found.head + body_only]


# ---------------------------------------------------------------- which objects may be changed

@dataclass
class Function:
    """Which objects every local name may point to, and which objects may be changed.

    Objects are strings: one per argument and one per expression that creates an object. The order
    of statements is ignored, so an object is counted for a name if it was ever assigned to it.
    """
    node: ast.FunctionDef
    names: dict                        # the globals of the module, to look up what is called
    loop: ast.For | None = None
    active: tuple = ()                 # functions being read, to stop at recursion
    points: dict = field(default_factory=dict)
    inside: dict = field(default_factory=dict)   # what an object may contain
    changed: dict = field(default_factory=dict)  # object -> {"loop", "outside"}
    returned: set = field(default_factory=set)
    unknown: set = field(default_factory=set)    # calls with no known effect, for the report
    callables: set = field(default_factory=set)  # objects made by lambda, def or partial
    closures: set = field(default_factory=set)   # only those made by lambda or def
    arrays: set = field(default_factory=set)       # objects that are certainly arrays of numbers
    overwritten: set = field(default_factory=set)  # places where a name's contents are fully replaced
    random: set = field(default_factory=set)       # where NumPy's global random generator may be used
    region: str = "outside"
    sees_locals: bool = False

    def __post_init__(self):
        arguments = self.node.args
        everything = arguments.posonlyargs + arguments.args + arguments.kwonlyargs
        everything += [a for a in (arguments.vararg, arguments.kwarg) if a]
        self.parameters = [a.arg for a in everything]
        self.points = {p: {"argument " + p} for p in self.parameters}
        self.locals = set(self.parameters)
        for node in ast.walk(self.node):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                self.locals.add(node.id)
            elif isinstance(node, (ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom, ast.Await)):
                raise Unsupported(f"{type(node).__name__} at line {node.lineno}")
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node is not self.node:
                self.locals.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                self.locals |= {(a.asname or a.name).split(".")[0] for a in node.names}
            elif isinstance(node, ast.ExceptHandler) and node.name:
                self.locals.add(node.name)
        self.calls = self._local_functions()
        before = None
        while before != (before := self._size()):
            self.block(self.node.body)

    def _size(self):
        return (sum(map(len, self.points.values())), sum(map(len, self.inside.values())),
                sum(map(len, self.changed.values())), len(self.returned))

    def _local_functions(self):
        """Local names that only ever hold known global functions (`step = step_dense`)."""
        values = {}
        for node in ast.walk(self.node):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    for name in ast.walk(target):
                        if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                            values.setdefault(name.id, []).append(node.value if target is name else None)
            elif isinstance(node, (ast.AugAssign, ast.For, ast.withitem, ast.NamedExpr, ast.AnnAssign)):
                target = getattr(node, "target", None) or getattr(node, "optional_vars", None)
                for name in ast.walk(target) if target else ():
                    if isinstance(name, ast.Name):
                        values.setdefault(name.id, []).append(None)
        found = {}
        for name, expressions in values.items():
            functions = [self.look_up(e) if e is not None else None for e in expressions]
            if name not in self.parameters and all(callable(f) for f in functions):
                found[name] = functions
        return found

    # ---- objects

    def reach(self, objects):
        """The objects and everything they may contain."""
        seen, todo = set(objects), list(objects)
        while todo:
            for inner in self.inside.get(todo.pop(), NOTHING):
                if inner not in seen:
                    seen.add(inner)
                    todo.append(inner)
        return seen

    def new(self, node, holds=()):
        name = f"object {node.lineno}:{node.col_offset}-{node.end_lineno}:{node.end_col_offset}"
        self.put_inside({name}, set(holds) - {name})
        return {name}

    def put_inside(self, containers, objects):
        for container in containers - self.arrays:
            self.inside.setdefault(container, set()).update(objects)

    def change(self, objects):
        for name in objects:
            self.changed.setdefault(name, set()).add(self.region)

    # ---- statements

    def block(self, statements):
        for statement in statements:
            outer = self.region
            if statement is self.loop:
                self.assign(statement.target, self.reach(self.value(statement.iter)))
                self.region = "loop"
                self.block(statement.body)
                self.region = outer
                self.block(statement.orelse)
            else:
                self.statement(statement)

    def statement(self, s):
        match s:
            case ast.Assign(targets=[ast.Tuple(elts=targets)], value=ast.Tuple(elts=values)) if (
                    len(targets) == len(values) and not any(isinstance(x, ast.Starred) for x in targets + values)):
                for target, value in zip(targets, [self.value(v) for v in values]):
                    self.assign(target, value)
            case ast.Assign(targets=targets, value=value):
                objects = self.value(value)
                for target in targets:
                    self.assign(target, objects)
            case ast.AnnAssign(target=target, value=value):
                if value is not None:
                    self.assign(target, self.value(value))
            case ast.AugAssign(target=target, value=value):
                added = self.value(value)
                if isinstance(target, ast.Name):
                    old = self.points.setdefault(target.id, set())
                    self.change(old)
                    if isinstance(s.op, (ast.Add, ast.BitOr)):   # a list or dict may take over elements
                        self.put_inside(old, self.reach(added) - added - old)
                    if not old or old - self.arrays:         # otherwise it stays the same array
                        old |= self.new(target)
                else:
                    self.change(self.value(target.value))
                    self.value(getattr(target, "slice", None))
            case ast.For(target=target, iter=iterable, body=body, orelse=orelse):
                self.assign(target, self.reach(self.value(iterable)))
                self.block(body)
                self.block(orelse)
            case ast.While(test=test, body=body, orelse=orelse) | ast.If(test=test, body=body, orelse=orelse):
                self.value(test)
                self.block(body)
                self.block(orelse)
            case ast.With(items=items, body=body):
                for item in items:
                    objects = self.value(item.context_expr)
                    if item.optional_vars is not None:
                        self.assign(item.optional_vars, self.reach(objects))
                self.block(body)
            case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=final):
                self.block(body)
                for handler in handlers:
                    self.block(handler.body)
                self.block(orelse)
                self.block(final)
            case ast.Return(value=value):
                self.returned |= self.reach(self.value(value))
            case ast.Expr(value=value):
                self.value(value)
            case ast.Raise(exc=error):
                self.value(error)
            case ast.Assert(test=test, msg=message):
                self.value(test)
                self.value(message)
            case ast.Delete(targets=targets):
                for target in targets:
                    if not isinstance(target, ast.Name):
                        self.change(self.value(target.value))
            case ast.FunctionDef(name=name):
                made = self.new(s, self.captured(s))
                self.callables |= made
                self.closures |= made
                self.points.setdefault(name, set()).update(made)
            case ast.Import() | ast.ImportFrom() | ast.Pass() | ast.Break() | ast.Continue():
                pass
            case _:
                raise Unsupported(f"{type(s).__name__} at line {s.lineno}")

    def assign(self, target, objects):
        match target:
            case ast.Name(id=name):
                self.points.setdefault(name, set()).update(objects)
            case ast.Tuple(elts=parts) | ast.List(elts=parts):
                for part in parts:
                    self.assign(part, self.reach(objects))
            case ast.Starred(value=value):
                self.assign(value, self.new(target, self.reach(objects)))
            case ast.Subscript(value=base) | ast.Attribute(value=base):
                owners = self.value(base)
                self.value(getattr(target, "slice", None))
                self.change(owners)
                if (isinstance(target, ast.Subscript) and isinstance(base, ast.Name)
                        and ast.unparse(target.slice) == ":"):
                    self.overwritten.add((base.lineno, base.col_offset))
                if not stores_a_copy(target):
                    self.put_inside(owners, set(objects) - owners)
            case _:
                raise Unsupported(f"assignment to {type(target).__name__}")

    def may_use_random(self, e):
        """Note a direct use of the global generator, such as `np.random.rand` or `np.random.mtrand._rand`."""
        found = self.look_up(e)
        if GLOBAL_RANDOM in (found, getattr(found, "__self__", None)):
            self.random.add(self.region)

    # ---- expressions: each returns the objects its value may be, and records changes

    def value(self, e):
        match e:
            case None | ast.Constant():
                return set()
            case ast.Name(id=name):
                if name in self.locals:
                    return set(self.points.get(name, ()))
                self.may_use_random(e)
                return set() if isinstance(self.look_up(e), IMMUTABLE) else {"global " + name}
            case ast.BinOp(left=left, right=right):
                a, b = self.value(left), self.value(right)
                return self.new(e, self.reach(a | b) - a - b)
            case ast.UnaryOp(operand=operand):
                self.value(operand)
                return self.new(e)
            case ast.Compare(left=left, comparators=others):
                for part in [left, *others]:
                    self.value(part)
                return self.new(e)
            case ast.BoolOp(values=parts):
                return set().union(*[self.value(p) for p in parts])
            case ast.IfExp(test=test, body=body, orelse=orelse):
                self.value(test)
                return self.value(body) | self.value(orelse)
            case ast.Tuple(elts=parts) | ast.List(elts=parts) | ast.Set(elts=parts):
                return self.new(e, set().union(*[self.value(p) for p in parts]))
            case ast.Dict(keys=keys, values=values):
                return self.new(e, set().union(*[self.value(p) for p in [*keys, *values]]))
            case ast.Starred(value=value):
                return self.reach(self.value(value))
            case ast.Slice(lower=a, upper=b, step=c):
                for part in (a, b, c):
                    self.value(part)
                return set()
            case ast.Attribute(value=base, attr=attribute):
                if self.is_global(e):
                    self.may_use_random(e)
                    return set() if isinstance(self.look_up(e), IMMUTABLE) else {"global " + ast.unparse(e)}
                objects = self.value(base)
                return set() if attribute in effects.PLAIN_ATTRIBUTES else self.reach(objects)
            case ast.Subscript(value=base, slice=index):
                self.value(index)
                return self.reach(self.value(base))
            case ast.JoinedStr(values=parts):
                for part in parts:
                    self.value(part)
                return set()
            case ast.FormattedValue(value=value):
                self.value(value)
                return set()
            case ast.NamedExpr(target=target, value=value):
                objects = self.value(value)
                self.assign(target, objects)
                return objects
            case ast.Lambda():
                made = self.new(e, self.captured(e))
                self.callables |= made
                self.closures |= made
                return made
            case ast.ListComp() | ast.SetComp() | ast.GeneratorExp() | ast.DictComp():
                for part in e.generators:
                    self.assign(part.target, self.reach(self.value(part.iter)))
                    for test in part.ifs:
                        self.value(test)
                parts = [e.key, e.value] if isinstance(e, ast.DictComp) else [e.elt]
                return self.new(e, set().union(*[self.value(p) for p in parts]))
            case ast.Call():
                return self.call(e)
            case _:
                raise Unsupported(f"{type(e).__name__} at line {e.lineno}")

    def captured(self, function):
        names = {n.id for n in ast.walk(function) if isinstance(n, ast.Name)} & self.locals
        return set().union(*[self.points.get(n, set()) for n in names])

    # ---- calls

    def is_global(self, e):
        while isinstance(e, ast.Attribute):
            e = e.value
        return isinstance(e, ast.Name) and e.id not in self.locals

    def look_up(self, e):
        """The real object behind a global name such as `np.linalg.svd`, or None."""
        if not self.is_global(e):
            return None
        parts = ast.unparse(e).split(".")
        builtin = importlib.import_module("builtins")
        found = self.names.get(parts[0], getattr(builtin, parts[0], None))
        for part in parts[1:]:
            found = getattr(found, part, None)
        return found

    def call(self, e):
        given = [(k, self.value(a)) for k, a in enumerate(e.args)]
        given += [(k.arg, self.value(k.value)) for k in e.keywords]
        spread = any(isinstance(a, ast.Starred) for a in e.args) or any(k.arg is None for k in e.keywords)
        constants = {k.arg: getattr(k.value, "value", True) for k in e.keywords if k.arg}
        function = e.func
        if isinstance(function, ast.Subscript) and isinstance(self.look_up(function.value), type):
            function = function.value          # `list[int]()` makes a list
        owner = None
        if isinstance(function, ast.Name) and function.id in self.calls:
            candidates = self.calls[function.id]
        elif self.is_global(function):
            self.may_use_random(function)
            candidates = [self.look_up(function)]
        else:
            candidates = [None]
            owner = self.value(function.value if isinstance(function, ast.Attribute) else function)
        if candidates in ([locals], [vars], [eval], [exec]):
            self.sees_locals = True
            return self.new(e, set().union(*self.points.values()))
        if isinstance(function, ast.Attribute) and owner is not None:
            return self.method(e, function.attr, owner, given)
        result = set()
        overwrites = []
        for candidate in candidates:
            effect = None if candidate is None else self.effect_of(candidate, constants)
            if spread and effect is not None and effect.changes:
                effect = None              # it is not visible which argument is which
            overwrites.append(effect.overwrites if effect else NOTHING)
            if effect is None or effect.random:
                self.random.add(self.region)
            if effect is None:
                self.unknown.add(ast.unparse(function))
                # Calling a lambda or a partial may change what it holds, but not the callable itself.
                callables = {o for o in owner or () if o in self.callables}
                everything = self.reach(set().union(owner or set(), *[o for _, o in given])) - callables
                self.change(everything)
                result |= everything | self.new(e, everything)
            else:
                made = self.apply(e, effect, given)
                if candidate is functools.partial:
                    self.callables |= made
                if (getattr(candidate, "__module__", "") == "numpy" and candidate.__name__ in effects.MAKES_ARRAY
                        and "object" not in ast.unparse(e)):
                    self.arrays |= made
                result |= made
        for key, argument in [*enumerate(e.args), *((k.arg, k.value) for k in e.keywords)]:
            if isinstance(argument, ast.Name) and all(key in o for o in overwrites):
                if sum(isinstance(n, ast.Name) and n.id == argument.id for n in ast.walk(e)) == 1:
                    self.overwritten.add((argument.lineno, argument.col_offset))
        return result

    def apply(self, e, effect, given):
        shared = set()
        for key, objects in given:
            if key in effect.changes:
                self.change(objects if effect is effects.BUILTINS["next"] else self.reach(objects))
            if effect.shares is None or key in effect.shares:
                shared |= self.reach(objects)
        if effect.plain:
            return set()
        held = set().union(*[o for _, o in given]) if effect.holds else shared
        return shared | self.new(e, held)

    def method(self, e, name, owner, given):
        arguments = set().union(*[o for _, o in given])
        if name in effects.PURE_METHODS:
            effect, out = effects.PURE_METHODS[name]
            for key, objects in given:
                if key == "out" or (out is not None and key == out):
                    self.change(self.reach(objects))
                    owner = owner | objects
                    effect = effects.SHARES
            return self.new(e) if effect is effects.FRESH else self.reach(owner) | self.new(e)
        if name in effects.ADDING_METHODS:
            self.change(owner)
            self.put_inside(owner, self.reach(arguments) - owner)
            return set()
        if name in effects.REMOVING_METHODS:
            self.change(owner)
            return self.reach(owner)
        self.unknown.add("." + name)
        if name not in effects.GENERATOR_METHODS:
            self.random.add(self.region)
        everything = self.reach(owner | arguments)
        self.change(everything)
        return everything | self.new(e, everything)

    def effect_of(self, function, constants):
        known = effects.known_effect(function, constants)
        if known is not None:
            return known
        function = unwrap(function)
        if not isinstance(function, types.FunctionType) or function in self.active or len(self.active) > 12:
            return None
        return summary(function, (*self.active, function))


def stores_a_copy(target):
    """`x.flat[...] = v` and `x[:, 0] = v` only work on arrays, and those copy the numbers of v."""
    if not isinstance(target, ast.Subscript):
        return False
    index = target.slice
    return (isinstance(target.value, ast.Attribute) and target.value.attr == "flat"
            or isinstance(index, ast.Tuple) and any(isinstance(part, ast.Slice) for part in index.elts))


def unwrap(function):
    """Look through scikit-learn's own decorators, which only check arguments or limit threads."""
    while hasattr(function, "__wrapped__") and function.__module__.split(".")[0] == "sklearn":
        function = function.__wrapped__
    return function


@functools.lru_cache(maxsize=None)
def summary(function, active):
    """Read a Python function and describe it as an Effect, or None if it can't be read."""
    try:
        node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
        if any(isinstance(d, ast.Name) and d.id == "new" for d in getattr(node, "decorator_list", ())):
            return effects.FRESH               # Pythia's own declaration, trusted as in Pythia
        read = Function(node, function.__globals__, active=active)
    except (OSError, SyntaxError, TypeError, Unsupported):
        return None
    if not isinstance(node, ast.FunctionDef) or node.args.vararg or node.args.kwarg:
        return None
    changed, shared = set(), set()
    for position, name in enumerate(read.parameters):
        if "argument " + name in read.changed:
            changed |= {position, name}
        if "argument " + name in read.returned:
            shared |= {position, name}
    return Effect(frozenset(changed), frozenset(shared), random=bool(read.random))


# ---------------------------------------------------------------- the choice

@dataclass
class Choice:
    save: list          # what Pythia 1.5 saves
    last: list          # the part of `save` that is needed only when no updates are left
    locals: list        # what the paper's Locals baseline saves: every assigned local, no arguments
    changed: list       # arguments, and names made before the loop, whose contents the loop may change.
                        # NUMPY_RANDOM stands for NumPy's global random generator
    needed: list
    unknown_calls: list


def only_in_comprehensions(node):
    """Names such as `r` in `[f(r) for r in rows]`: no value of theirs exists outside the brackets."""
    def names(part):
        return [n.id for n in ast.walk(part) if isinstance(n, ast.Name)]

    inside, kinds = [], (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

    def visit(part):
        if isinstance(part, kinds):
            own = {n.id for g in part.generators for n in ast.walk(g.target) if isinstance(n, ast.Name)}
            first = names(part.generators[0].iter)          # this part is evaluated outside
            inside.extend(n for n in names(part) if n in own and n not in first)
            visit(part.generators[0].iter)
        else:
            for child in ast.iter_child_nodes(part):
                visit(child)

    visit(node)
    every, parameters = names(node), {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}
    return {n for n in inside if inside.count(n) == every.count(n)} - parameters


def names_to_save(code, loop, node, read, body_only):
    """The names to save, and those of them that are needed at all."""
    every_name = (set(code.co_varnames) | set(code.co_cellvars)) - only_in_comprehensions(node)
    # A nested function may read a name of this function at any time.
    captured = set(code.co_cellvars)

    def live(overwritten=NOTHING):
        return needed_at_head(code, loop, overwritten, body_only) & every_name | captured

    needed = every_name if read.sees_locals else live()

    # `x *= 2` on an array changes the array and leaves the name on the same object.
    in_place = {id(n.target) for n in ast.walk(loop) if isinstance(n, ast.AugAssign)}
    rebound = {n.id for part in [loop.target, *loop.body] for n in ast.walk(part)
               if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))
               and not (id(n) in in_place and read.points.get(n.id, set()) <= read.arrays)}
    rebound &= flow(code, loop).stored_for_next_update()     # `done = True; break` changes nothing for a save
    objects = {name: read.reach(read.points.get(name, ())) for name in every_name}
    if not read.sees_locals:
        # A name whose contents are replaced before they are read is not needed, if the loop does
        # not give it another object and no other needed name can reach the same object.
        for name in sorted(needed - live(read.overwritten) - rebound):
            others = set().union(*[objects[other] for other in needed - {name}])
            if not objects[name] & others:
                needed = needed - {name}
    in_loop = in_loop_changes(read)
    # A nested function is made again before the loop and reads the restored names. It can't be saved.
    fixed = {name for name in needed - rebound if read.points.get(name) and read.points[name] <= read.closures}
    needed = needed - fixed
    save = {name for name in needed if name in rebound or objects[name] & in_loop}
    # Restoring gives a saved name a new object. If an object is changed after the loop, every
    # needed name for it must be saved with it, or the change would be seen through one name only.
    grown = True
    while grown:
        shared = set().union(*[objects[name] for name in save]) & set(read.changed)
        more = {name for name in needed - save if objects[name] & shared}
        save |= more
        grown = bool(more)
    return save, needed


def definition(tree, function):
    """The node of "function" or "Class.method" in a parsed module, or None."""
    for part in function.split("."):
        found = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part]
        if not found:
            return None
        tree = found[-1]
    return tree if isinstance(tree, ast.FunctionDef) else None


def compiled(module_code, function):
    """The code object of "function" or "Class.method" in a compiled module."""
    for part in function.split("."):
        module_code = [c for c in module_code.co_consts if isinstance(c, types.CodeType) and c.co_name == part][-1]
    return module_code


def choose(source, names, function, line):
    """What to save for the loop at `line` of `function`. `names` are the module's globals."""
    tree = ast.parse(source)
    node = definition(tree, function)
    loops = [n for n in ast.walk(node) if isinstance(n, ast.For) and n.lineno == line] if node else []
    if len(loops) != 1:
        raise Unsupported(f"no `for` loop at line {line} of {function}")
    loop, = loops
    code = compiled(compile(source, "<source>", "exec", dont_inherit=True), function)
    read = Function(node, names, loop)
    save, needed = names_to_save(code, loop, node, read, body_only=False)
    always, _ = names_to_save(code, loop, node, read, body_only=True)
    assigned = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    save |= always
    # Names that the loop only changes in place are restored into the object from before the loop.
    in_loop = {n.id for part in [loop.target, *loop.body] for n in ast.walk(part)
               if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
    made_before = save - in_loop - set(read.parameters)
    changed = [p for p in read.parameters if "argument " + p in in_loop_changes(read)]
    changed += sorted(made_before) + [NUMPY_RANDOM] * ("loop" in read.random)
    return Choice(sorted(save), sorted(save - always), sorted(assigned - set(read.parameters)), changed, sorted(needed), sorted(read.unknown))


def in_loop_changes(read):
    return {o for o, regions in read.changed.items() if "loop" in regions}
