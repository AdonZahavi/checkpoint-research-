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
import random as python_random
import inspect
import sys
import textwrap
import types
import warnings

import numpy as np

from . import effects
from .effects import Effect
from .persist import ATOMS, LIBRARIES, NUMPY_RANDOM, PYTHON_RANDOM, uses_python_random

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
    # The loop head has the position of the word `for`, and in newer releases that of what is after `in`.
    places = {(loop.lineno, loop.col_offset), (loop.iter.lineno, loop.iter.col_offset)}
    heads = [k for k, i in enumerate(instructions) if i.opname == "FOR_ITER"
             and (i.positions.lineno, i.positions.col_offset) in places]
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
    results: set = field(default_factory=set)    # like `returned`, without what the results contain
    unknown: set = field(default_factory=set)    # calls with no known effect, for the report
    callables: set = field(default_factory=set)  # objects made by lambda, def or partial
    closures: set = field(default_factory=set)   # only those made by lambda or def
    arrays: set = field(default_factory=set)       # objects that are certainly arrays of numbers
    overwritten: set = field(default_factory=set)  # places where a name's contents are fully replaced
    random: set = field(default_factory=set)       # where NumPy's global random generator may be used
    harmless: set = field(default_factory=set)     # objects that stay the same when a loop goes through them
    lazy: dict = field(default_factory=dict)       # iterator made here -> the expressions it reads from, and their objects
    checks: set = field(default_factory=set)       # (expression, operation): harmless unless its class does it in Python
    made_by: dict = field(default_factory=dict)    # object -> its class, if that is written in Python
    streams: set = field(default_factory=set)      # certainly iterators: saved by value, they can't be filled again
    unread_calls: set = field(default_factory=set)    # calls that were assumed to change everything
    python_random: set = field(default_factory=set)   # where Python's own random generator is used
    global_names: set = field(default_factory=set)    # names declared with `global`
    globals_changed: dict = field(default_factory=dict)   # global variable that is certainly changed -> regions
    region: str = "outside"
    sees_locals: bool = False
    given: dict | None = None          # version "inputs": name -> value that it has whenever it is read
    kinds: dict = field(default_factory=dict)    # version "inputs": name -> type, where only that is known

    def __post_init__(self):
        arguments = self.node.args
        everything = arguments.posonlyargs + arguments.args + arguments.kwonlyargs
        everything += [a for a in (arguments.vararg, arguments.kwarg) if a]
        self.parameters = [a.arg for a in everything]
        self.points = {p: {"argument " + p} for p in self.parameters}
        self.arrays |= {"argument " + p for p in self.parameters if self.is_plain_array(p)}
        self.harmless |= self.arrays | {"argument " + a.arg for a in everything if effects.harmless_note(a.annotation)}
        self.locals = set(self.parameters)
        for node in ast.walk(self.node):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                self.locals.add(node.id)
            elif isinstance(node, ast.Global):
                self.global_names |= {*node.names}
            elif isinstance(node, (ast.Nonlocal, ast.Yield, ast.YieldFrom, ast.Await)):
                raise Unsupported(f"{type(node).__name__} at line {node.lineno}")
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node is not self.node:
                self.locals.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                self.locals |= {(a.asname or a.name).split(".")[0] for a in node.names}
            elif isinstance(node, ast.ExceptHandler) and node.name:
                self.locals.add(node.name)
        self.locals -= self.global_names
        in_loop = ast.walk(self.loop if self.loop is not None else self.node)
        self.rebound = {n.id for n in in_loop if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
        self.calls = self._local_functions()
        nested = [n for n in ast.walk(self.node) if isinstance(n, (ast.FunctionDef, ast.Lambda)) and n is not self.node]
        self.nested_random = any(isinstance(n, (ast.Name, ast.Attribute)) and self.uses_python(self.look_up(n))
                                 for function in nested for n in ast.walk(function))
        before = None
        while before != (before := self._size()):
            self.block(self.node.body)

    def _size(self):
        return (sum(map(len, self.points.values())), sum(map(len, self.inside.values())),
                sum(map(len, self.changed.values())), len(self.returned), len(self.results),
                len(self.random), len(self.python_random), sum(map(len, self.globals_changed.values())), sum(len(objects) for sources in self.lazy.values() for _, objects in sources.values()),
                len(self.made_by), len(self.checks))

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

    # ---- what is known about the inputs (version "inputs")

    def is_plain_array(self, name):
        value = (self.given or {}).get(name)
        return type(value) is np.ndarray and value.dtype != object

    def actual(self, e):
        """The value of an expression, if it is a name with a known value."""
        return self.given.get(e.id) if self.given and isinstance(e, ast.Name) else None

    def own_method(self, function):
        """The Python function behind `object.name`, if the type of the object is known."""
        if self.given is None or not (isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name)):
            return None
        name = function.value.id
        kind = type(self.given[name]) if self.given.get(name) is not None else self.kinds.get(name)
        found = inspect.getattr_static(kind, function.attr, None) if kind is not None else None
        hidden = function.attr in getattr(self.given.get(name), "__dict__", ())
        return found if isinstance(found, types.FunctionType) and not hidden else None

    def told(self, function, e, shift=0):
        """What the caller knows about the arguments of a function: types, and functions."""
        try:
            parameters = [p.name for p in inspect.signature(function).parameters.values()]
        except (TypeError, ValueError):
            return ()
        found = []
        for key, part in [*enumerate(e.args, shift), *((k.arg, k.value) for k in e.keywords)]:
            if isinstance(part, ast.Starred):
                break
            name = parameters[key] if isinstance(key, int) and key < len(parameters) else key
            value = self.actual(part)
            if isinstance(value, types.FunctionType):
                found.append((name, value))
            elif value is not None or isinstance(part, ast.Name) and part.id in self.kinds:
                found.append((name, type(value) if value is not None else self.kinds[part.id]))
        return tuple(found)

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

    def quiet_method(self, kind, name):
        """True if a class has a Python method that leaves everything as it is."""
        function = inspect.getattr_static(kind, name, None)
        effect = self.effect_of(function, {}) if isinstance(function, types.FunctionType) else None
        return effect is not None and effects.nothing(effect)

    def own_kind(self, objects, name):
        """True if one of the objects belongs to a class whose own method `name` may change something."""
        return any(isinstance(inspect.getattr_static(self.made_by[o], name, None), types.FunctionType)
                   and not self.quiet_method(self.made_by[o], name)
                   or any(self.effect_of(f, {}) is None or not effects.nothing(self.effect_of(f, {}))
                          for f in effects.property_code(self.made_by[o], name)) for o in objects if o in self.made_by)

    def look_inside(self, objects, operation):
        """The same question as in `check`, for objects without a name of their own, such as `agents[k]`: it is asked
        for everything inside the names through which they can be reached."""
        if self.loop is not None and self.region != "loop":
            return
        names = self.locals - self.rebound if self.loop is not None else self.parameters
        objects = objects - self.harmless
        for name in names if objects else ():
            if self.reach(self.points.get(name, ())) & objects:
                self.checks.add((name, "inside " + operation.removeprefix("inside ")))

    def check(self, e, operation, inside=""):
        """Leave a question to the moment when the loop starts: does this operation run Python code of the object's
        own class, which may change it? True if that can be asked, for a name that the loop does not assign.
        In a function that the loop calls, the question is passed on to the caller. `inside` is a part of the object."""
        root = e
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name) or root.id not in self.locals or root.id in self.rebound:
            return False
        if self.loop is None and (root.id not in self.parameters or operation in ("__iter__", "__enter__", "__exit__")):
            return False
        if self.loop is not None and self.region != "loop":
            return False
        self.checks.add((ast.unparse(e) + inside, operation))
        return True

    def use(self, e, objects, operation, inside=""):
        """An operation that is harmless for arrays, lists and dicts, and may not be for other objects."""
        if objects <= self.harmless or self.check(e, operation, inside):
            return
        self.look_inside(objects, operation)
        operation = operation.removeprefix("inside ")
        names = {"operators": effects.OPERATORS, "special": effects.SPECIAL}.get(operation, [operation.removeprefix(".")])
        if operation == "special":            # the classes of these libraries change nothing there
            objects = {o for o in objects if o in self.made_by
                       and self.made_by[o].__module__.split(".")[0] not in (*LIBRARIES, *sys.stdlib_module_names)}
        if any(self.own_kind(objects, name) for name in names):
            self.change(self.reach(objects))
            self.random.add(self.region)

    def go_through(self, e, objects, marked=False, unknown=True):
        """Reading an object from start to end may change it: an iterator moves on, and a data loader may
        shuffle. Arrays, and lists and dicts made here, stay the same. `marked` is the loop with the checkpoints:
        it goes on reading during the updates, so what an unknown call changed before the loop is not enough.
        Without `unknown`, an object that nothing is known about is left alone."""
        seen, todo = set(), [(e, objects)]
        while todo:
            place, items = todo.pop()
            if id(place) in self.unread_calls and not (marked and not effects.draws(place)):
                continue                      # the call itself was assumed to change everything
            if (isinstance(place, ast.Call) and effects.makes_array(self.look_up(place.func))
                    or isinstance(place, ast.Attribute) and place.attr == "T"):       # an array
                continue
            for item in items - seen - self.harmless:
                seen.add(item)
                kind = self.made_by.get(item)
                if item in self.lazy:
                    self.change({item})
                    todo.extend(self.lazy[item].values())
                elif item.startswith("global ") and isinstance(
                        self.look_up(ast.parse(item.removeprefix("global "), mode="eval").body), effects.HARMLESS):
                    continue
                elif kind is not None and self.quiet_method(kind, "__iter__"):
                    continue
                elif item not in self.streams and self.check(place, "__iter__"):
                    continue
                elif unknown or kind is not None:
                    self.look_inside({item}, "call")
                    self.change(self.reach({item}))
                    self.random.add(self.region)

    def uses_python(self, found):
        """True for Python's own random generator, its functions, and a Python function that may call them."""
        if python_random._inst in (found, getattr(found, "__self__", None)):
            return True
        return isinstance(found, types.FunctionType) and uses_python_random(found) and (
            (effect := self.effect_of(found, {})) is None or effect.python_random)

    def change_global(self, e):
        """Note that a statement changes a global variable, or something inside it."""
        while isinstance(e, (ast.Attribute, ast.Subscript)):
            e = e.value
        if isinstance(e, ast.Name) and e.id not in self.locals:
            self.globals_changed.setdefault(e.id, set()).add(self.region)

    # ---- statements

    def block(self, statements):
        for statement in statements:
            outer = self.region
            if statement is self.loop:
                objects = self.value(statement.iter)
                self.assign(statement.target, self.reach(objects))
                self.region = "loop"
                self.go_through(statement.iter, objects, marked=True)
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
                if any(isinstance(target, (ast.Tuple, ast.List)) for target in targets):
                    self.go_through(value, objects, unknown=False)
                for target in targets:
                    self.assign(target, objects)
            case ast.AnnAssign(target=target, value=value):
                if value is not None:
                    self.assign(target, self.value(value))
            case ast.AugAssign(target=target, value=value):
                added = self.value(value)
                self.change_global(target)
                if isinstance(target, ast.Name):
                    old = self.points.setdefault(target.id, set())
                    self.change(old)
                    if isinstance(s.op, (ast.Add, ast.BitOr)):   # a list or dict may take over elements
                        self.put_inside(old, self.reach(added) - added - old)
                    if not old or old - self.arrays:         # otherwise it stays the same array
                        old |= self.new(target)
                else:
                    self.change(self.value(target.value))
                    self.test(getattr(target, "slice", None))
            case ast.For(target=target, iter=iterable, body=body, orelse=orelse):
                objects = self.value(iterable)
                self.go_through(iterable, objects)
                self.assign(target, self.reach(objects))
                self.block(body)
                self.block(orelse)
            case ast.While(test=test, body=body, orelse=orelse) | ast.If(test=test, body=body, orelse=orelse):
                self.test(test)
                self.block(body)
                self.block(orelse)
            case ast.With(items=items, body=body):
                for item in items:
                    objects = self.value(item.context_expr)
                    entering = item.context_expr             # entering and leaving may change it
                    if id(entering) not in self.unread_calls and not (
                            self.check(entering, "__enter__") and self.check(entering, "__exit__")):
                        self.look_inside(objects, "call")
                        self.change(self.reach(objects))
                        if not isinstance(item.context_expr, ast.Call):
                            self.random.add(self.region)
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
                objects = self.value(value)
                self.results |= objects
                self.returned |= self.reach(objects)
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
                if not own_defaults(s):
                    self.closures |= made
                self.points.setdefault(name, set()).update(made)
            case ast.Import() | ast.ImportFrom() | ast.Pass() | ast.Break() | ast.Continue() | ast.Global():
                pass
            case _:
                raise Unsupported(f"{type(s).__name__} at line {s.lineno}")

    def assign(self, target, objects):
        if not isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
            self.change_global(target)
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
                self.test(getattr(target, "slice", None))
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
        if python_random._inst in (found, getattr(found, "__self__", None)):
            self.python_random.add(self.region)

    # ---- expressions: each returns the objects its value may be, and records changes

    def value(self, e):
        match e:
            case None | ast.Constant():
                return set()
            case ast.Name(id=name):
                if self.given and name in self.given and isinstance(self.given[name], ATOMS):
                    return set()
                if name in self.locals:
                    return set(self.points.get(name, ()))
                self.may_use_random(e)
                return set() if isinstance(self.look_up(e), IMMUTABLE) else {"global " + name}
            case ast.BinOp(left=left, right=right):
                a, b = self.value(left), self.value(right)
                self.use(left, a, "operators")
                self.use(right, b, "operators")
                return self.plain(self.new(e, self.reach(a | b) - a - b))
            case ast.UnaryOp(op=ast.Not(), operand=operand):
                self.test(operand)
                return set()
            case ast.UnaryOp(operand=operand):
                self.use(operand, self.value(operand), "operators")
                return self.plain(self.new(e))
            case ast.Compare(left=left, ops=signs, comparators=others):
                for sign, part in zip([None, *signs], [left, *others]):
                    if isinstance(sign, (ast.In, ast.NotIn)):
                        objects = self.value(part)
                        self.go_through(part, objects, unknown=False)
                        self.use(part, objects, "__contains__")
                    else:
                        self.use(part, self.value(part), "operators")
                return self.plain(self.new(e))
            case ast.BoolOp(values=parts):
                return set().union(*[self.test(p) for p in parts])
            case ast.IfExp(test=test, body=body, orelse=orelse):
                self.test(test)
                return self.value(body) | self.value(orelse)
            case ast.Tuple(elts=parts) | ast.List(elts=parts) | ast.Set(elts=parts):
                return self.plain(self.new(e, set().union(*[self.value(p) for p in parts])))
            case ast.Dict(keys=keys, values=values):
                return self.plain(self.new(e, set().union(*[self.value(p) for p in [*keys, *values]])))
            case ast.Starred(value=value):
                objects = self.value(value)
                self.go_through(value, objects)
                return self.reach(objects)
            case ast.Slice(lower=a, upper=b, step=c):
                for part in (a, b, c):
                    self.value(part)
                return set()
            case ast.Attribute(value=base, attr=attribute):
                if self.is_global(e):
                    self.may_use_random(e)
                    return set() if isinstance(self.look_up(e), IMMUTABLE) else {"global " + ast.unparse(e)}
                objects = self.value(base)
                if attribute not in effects.PLAIN_ATTRIBUTES:
                    self.use(base, objects, "." + attribute)
                return set() if attribute in effects.PLAIN_ATTRIBUTES else self.reach(objects)
            case ast.Subscript(value=base, slice=index):
                self.test(index)
                objects = self.value(base)
                self.use(base, objects, "__getitem__")
                return self.reach(objects)
            case ast.JoinedStr(values=parts):
                for part in parts:
                    self.value(part)
                return set()
            case ast.FormattedValue(value=value):
                self.test(value)
                return set()
            case ast.NamedExpr(target=target, value=value):
                objects = self.value(value)
                self.assign(target, objects)
                return objects
            case ast.Lambda():
                made = self.new(e, self.captured(e))
                self.callables |= made
                if not own_defaults(e):
                    self.closures |= made
                return made
            case ast.ListComp() | ast.SetComp() | ast.GeneratorExp() | ast.DictComp():
                sources = {}
                for part in e.generators:
                    objects = self.value(part.iter)
                    sources[id(part.iter)] = part.iter, objects
                    if not isinstance(e, ast.GeneratorExp):
                        self.go_through(part.iter, objects)
                    self.assign(part.target, self.reach(objects))
                    for test in part.ifs:
                        self.test(test)
                parts = [e.key, e.value] if isinstance(e, ast.DictComp) else [e.elt]
                made = self.new(e, set().union(*[self.value(p) for p in parts]))
                if not isinstance(e, ast.GeneratorExp):
                    return self.plain(made)
                self.lazy.update(dict.fromkeys(made, sources))
                return made
            case ast.Call():
                return self.call(e)
            case _:
                raise Unsupported(f"{type(e).__name__} at line {e.lineno}")

    def test(self, e):
        """The value of something that is tested, used as an index or written as text."""
        objects = self.value(e)
        if objects:
            self.use(e, objects, "special")
        return objects

    def plain(self, objects):
        self.harmless |= objects
        return objects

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
        constants = {k.arg: k.value.value if isinstance(k.value, ast.Constant) else effects.NOT_KNOWN
                     for k in e.keywords if k.arg}
        function = e.func
        if isinstance(function, ast.Subscript) and isinstance(self.look_up(function.value), type):
            function = function.value          # `list[int]()` makes a list
        owner = None
        if isinstance(function, ast.Name) and function.id in self.calls:
            candidates = self.calls[function.id]
        elif callable(self.actual(function)):
            candidates = [self.actual(function)]
            owner = self.value(function)
        elif (method := self.own_method(function)) is not None:
            owner = self.value(function.value)
            effect = self.effect_of(method, constants, self.told(method, e, 1) + self.told_self(method, function))
            if effect is not None:
                if effect.random:
                    self.random.add(self.region)
                self.note(effect)
                return self.apply(e, effect, [(0, owner), *((k + 1 if isinstance(k, int) else k, o) for k, o in given)],
                                  spread, method)
            candidates = [None]
        elif self.is_global(function):
            self.may_use_random(function)
            candidates = [self.look_up(function)]
        else:
            candidates = [None]
            owner = self.value(function.value if isinstance(function, ast.Attribute) else function)
        if candidates in ([locals], [vars], [eval], [exec]):
            self.sees_locals = True
            return self.new(e, set().union(*self.points.values()))
        if isinstance(function, ast.Attribute) and owner is not None and self.own_method(function) is None:
            return self.method(e, function.attr, owner, given)
        result = set()
        overwrites = []
        for candidate in candidates:
            told = self.told(candidate, e) if self.given is not None and candidate is not None else ()
            by_place = {**effects.by_place(candidate, e), **constants}
            effect = None if candidate is None else self.effect_of(candidate, by_place, told)
            if candidate in (getattr, hasattr) and len(e.args) > 1:      # reads an attribute, perhaps a property
                named = e.args[1].value if isinstance(e.args[1], ast.Constant) else "*"
                self.use(e.args[0], given[0][1], f".{named}")
            if effect is not None and (effects.makes_array(candidate) or candidate in effects.READS_ALL
                                       or getattr(candidate, "__module__", None) == "builtins"):
                for argument, (_, objects) in zip([*e.args, *(k.value for k in e.keywords)], given):
                    self.use(argument, objects, "special")
                    if candidate in effects.READS_ALL:       # `sorted` compares what is inside
                        self.look_inside(self.reach(objects), "special")
            if effect is not None and self.calls_back(candidate, e, given):
                effect = None
            if self.given is None and spread and effect is not None and effect.changes:
                effect = None              # it is not visible which argument is which
            overwrites.append(effect.overwrites if effect else NOTHING)
            if effect is None and candidate is None and isinstance(function, ast.Name) and self.check(function, "draws"):
                pass                          # a function that was given: it is known when the loop starts
            elif effect is None or effect.random:
                self.random.add(self.region)
            self.note(effect)
            for position, name, inside, operation in effect.checks if effect is not None and not spread else ():
                for argument, (key, objects) in zip([*e.args, *(k.value for k in e.keywords)], given):
                    if key in (position, name):
                        self.use(argument, objects, operation, inside)
            if effect is None:
                self.unknown.add(ast.unparse(function))
                if self.given is not None and isinstance(function, ast.Attribute) and self.is_global(function):
                    self.change({"global " + ast.unparse(function.value)})     # `seen.append` changes `seen`
                # Calling a lambda or a partial may change what it holds, but not the callable itself.
                callables = {o for o in owner or () if o in self.callables}
                everything = self.reach(set().union(owner or set(), *[o for _, o in given])) - callables
                self.change(everything)
                self.unread_calls.add(id(e))
                self.ask_python_random(function, "call", candidate, everything)
                made = self.new(e, everything)
                if (getattr(candidate, "__module__", None) or "").strip("_") in ("itertools", "csv", "io"):
                    self.streams |= made
                if isinstance(candidate, type) and not candidate.__flags__ & 256:    # not built into Python
                    self.made_by.update(dict.fromkeys(made, candidate))
                result |= everything | made
            else:
                if candidate in effects.READS_ALL and not (candidate in (min, max) and len(e.args) > 1):
                    for argument, (_, objects) in zip(e.args, given):
                        self.go_through(argument, objects)
                elif effects.makes_array(candidate):
                    for argument, (_, objects) in zip(e.args, given):
                        self.go_through(argument, objects, unknown=candidate is np.fromiter)
                made = self.apply(e, effect, given, spread and self.given is not None, candidate)
                fresh = {o for o in made if o.startswith(f"object {e.lineno}:{e.col_offset}-{e.end_lineno}:{e.end_col_offset}")}
                if candidate in effects.LAZY:
                    self.lazy.update(dict.fromkeys(fresh, {
                        id(part): (part, o) for part, (_, o) in zip([*e.args, *(k.value for k in e.keywords)], given)}))
                elif effects.makes_array(candidate) or candidate in effects.HARMLESS or candidate in effects.READS_ALL or candidate in effects.ARITHMETIC or effect.harmless:
                    self.plain(fresh)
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

    def calls_back(self, function, e, given):
        """True if a known library function receives a function that may change something, and may call it."""
        module = (getattr(function, "__module__", None) or "").split(".")[0]
        if function not in effects.CALLS_BACK and module not in ("numpy", "scipy"):
            return False
        names = effects.parameter_names(function)
        for (key, objects), part in zip(given, [*e.args, *(k.value for k in e.keywords)]):
            name = names[key] if isinstance(key, int) and key < len(names) else key
            called = name in effects.CALLBACK_NAMES or function in (map, filter) and key == 0
            if isinstance(part, ast.Lambda):
                if not self.quiet(part):
                    return True
            elif objects & self.callables:
                return True
            elif self.is_global(part):
                found = self.look_up(part)
                if callable(found) and not isinstance(found, type):
                    effect = self.effect_of(found, {})
                    if effect is None or not effects.nothing(effect):
                        return True
            elif isinstance(part, ast.Attribute) and part.attr in (
                    effects.ADDING_METHODS | effects.REMOVING_METHODS | effects.GENERATOR_METHODS):
                return True
            elif called and not isinstance(part, ast.Constant):
                return True
        return False

    def quiet(self, function):
        """True if everything that a lambda calls is known to change nothing."""
        for part in ast.walk(function.body):
            if isinstance(part, ast.NamedExpr):
                return False
            if isinstance(part, ast.Call):
                if isinstance(part.func, ast.Attribute) and not self.is_global(part.func):
                    if part.func.attr not in effects.PURE_METHODS or part.keywords:
                        return False
                    continue
                found = self.look_up(part.func)
                effect = self.effect_of(found, {}) if found is not None else None
                if effect is None or not effects.nothing(effect) or part.keywords:
                    return False
        return True

    def ask_python_random(self, e, operation, function=None, objects=NOTHING):
        """Python's own random generator is saved only if a function that can't be read may use it."""
        if self.nested_random or function is not None and uses_python_random(function):
            self.python_random.add(self.region)
        else:
            self.check(e, operation)
            self.look_inside(objects, "call")

    def note(self, effect):
        """What a function that was read does to Python's random generator and to global variables."""
        if effect is not None and effect.python_random:
            self.python_random.add(self.region)
        for name in effect.global_names if effect is not None else ():
            self.globals_changed.setdefault(name, set()).add(self.region)

    def told_self(self, method, function):
        """The type of the object that a method belongs to."""
        name, first = function.value.id, next(iter(inspect.signature(method).parameters), None)
        value = self.given.get(name)
        return ((first, type(value) if value is not None else self.kinds[name]),)

    def apply(self, e, effect, given, spread=False, function=None):
        shared = set()
        if spread:                            # from the first `*x` on, a value may be for any parameter
            first = next((k for k, a in enumerate(e.args) if isinstance(a, ast.Starred)), len(e.args))
            later = {k for k in (*effect.changes, *(effect.shares or ())) if isinstance(k, str) or k >= first}
            for key, objects in given:
                if key is None or isinstance(key, int) and key >= first:
                    if later & effect.changes:
                        self.change(self.reach(objects))
                    if effect.shares is None or later & effect.shares:
                        shared |= self.reach(objects)
        for key, objects in given:
            if key in effect.changes:
                if function is next:
                    self.go_through(e.args[0], objects)
                else:
                    self.change(self.reach(objects))
            if effect.shares is None or key in effect.shares:
                shared |= self.reach(objects)
        if effect.plain:
            return set()
        held = set().union(*[o for _, o in given]) if effect.holds else shared
        return shared | self.new(e, held)

    def method(self, e, name, owner, given):
        arguments = set().union(*[o for _, o in given])
        # These tables describe the methods of arrays, lists and dicts. A class of the user's may have a
        # method of the same name that does something else, and `x.get()` is not a method of a dict.
        other = (self.own_kind(owner, name) or name == "get" and not given
                 or name == "update" and len(e.args) > 1)
        if not other and {*effects.PURE_METHODS, *effects.ADDING_METHODS, *effects.REMOVING_METHODS} & {name}:
            if not self.check(e.func.value, name):
                self.look_inside(owner, name)
        if name in effects.PURE_METHODS and not other:
            effect, out = effects.PURE_METHODS[name]
            for argument, (_, objects) in zip([*e.args, *(k.value for k in e.keywords)], given):
                self.use(argument, objects, "special")
            for key, objects in given:
                if key == "out" or (out is not None and key == out):
                    self.change(self.reach(objects))
                    owner = owner | objects
                    effect = effects.SHARES
            return self.new(e) if effect is effects.FRESH else self.reach(owner) | self.new(e)
        if name in effects.ADDING_METHODS | effects.REMOVING_METHODS and not other:
            self.change_global(e.func.value)
        if name in effects.ADDING_METHODS and not other:
            self.change(owner)
            if name in ("extend", "update"):
                for argument, (_, objects) in zip(e.args, given):
                    self.go_through(argument, objects)
            self.put_inside(owner, self.reach(arguments) - owner)
            return set()
        if name in effects.REMOVING_METHODS and not other:
            self.change(owner)
            return self.reach(owner)
        self.unknown.add("." + name)
        self.unread_calls.add(id(e))
        self.ask_python_random(e.func.value, "call " + name, objects=self.reach(owner | arguments))
        if name not in effects.GENERATOR_METHODS:
            self.random.add(self.region)
        everything = self.reach(owner | arguments)
        self.change(everything)
        return everything | self.new(e, everything)

    def effect_of(self, function, constants, told=()):
        known = effects.known_effect(function, constants)
        if known is not None:
            return known
        if self.given is not None:
            if isinstance(function, functools.partial) or isinstance(function, types.MethodType):
                return self.effect_of_wrapped(function, constants)
            declared = effects.declared_effect(function) if "cython_function" in type(function).__name__ else None
            if declared is not None:
                return declared
        function = unwrap(function)
        if not isinstance(function, types.FunctionType) or function in self.active or len(self.active) > 12:
            return None
        return summary(function, (*self.active, function), self.given is not None, told)

    def effect_of_wrapped(self, function, constants):
        """The effect of a method or a partial, or None if it may change what it holds."""
        partial = isinstance(function, functools.partial)
        held = len(function.args) if partial else 1
        effect = self.effect_of(function.func if partial else function.__func__, constants)
        fixed = {*range(held), *(function.keywords if partial else ())}
        if effect is None or fixed & effect.changes or effect.shares is None or fixed & effect.shares:
            return None
        def move(keys):
            return frozenset(k - held if isinstance(k, int) else k for k in keys)
        return Effect(move(effect.changes), move(effect.shares), random=effect.random)


def stores_a_copy(target):
    """`x.flat[...] = v` and `x[:, 0] = v` only work on arrays, and those copy the numbers of v."""
    if not isinstance(target, ast.Subscript):
        return False
    index = target.slice
    return (isinstance(target.value, ast.Attribute) and target.value.attr == "flat"
            or isinstance(index, ast.Tuple) and any(isinstance(part, ast.Slice) for part in index.elts))


def unwrap(function):
    """Look through scikit-learn's own decorators, which only check arguments or limit threads, and TensorLy's,
    which only pass the call on to NumPy or another library."""
    while hasattr(function, "__wrapped__") and function.__module__.split(".")[0] in ("sklearn", "tensorly"):
        function = function.__wrapped__
    return function


def own_defaults(node):
    """True if a nested function holds an object of its own as a default value, which its calls may change."""
    return any(not isinstance(part, ast.Constant) for part in [*node.args.defaults, *node.args.kw_defaults] if part)


def function_node(function):
    """The source of a function as a tree. A lambda is found only if it is the only one in its statement."""
    text = textwrap.dedent(inspect.getsource(function))
    if function.__name__ != "<lambda>":
        return ast.parse(text).body[0]
    try:
        tree = ast.parse(text)
    except SyntaxError:                       # part of a longer statement: `f(x, lambda y: y + 1,`
        tree = ast.parse(text[text.index("lambda"):].rstrip().rstrip(",)"))
    found, = [n for n in ast.walk(tree) if isinstance(n, ast.Lambda)]
    return ast.copy_location(ast.FunctionDef("lambda_", found.args, [ast.copy_location(ast.Return(found.body), found)],
                                             [], type_params=[]), found)


def known_inside(node, function, told):
    """What is known inside a function: what its caller knows, and what its closure holds."""
    stored = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
    given = {name: value for name, value in told if name not in stored and isinstance(value, types.FunctionType)}
    return given, {name: value for name, value in told if name not in stored and isinstance(value, type)}


@functools.lru_cache(maxsize=None)
def summary(function, active, inputs=False, told=()):
    """Read a Python function and describe it as an Effect, or None if it can't be read.

    With `inputs`, `told` holds what the caller knows about the arguments."""
    if not inputs and (function.__name__ == "<lambda>" or {*function.__code__.co_freevars} - {"__class__"}):
        return None                            # it may change what it holds from the function around it
    try:
        node = function_node(function) if inputs else ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
        if any(isinstance(d, ast.Name) and d.id == "new" for d in getattr(node, "decorator_list", ())):
            return effects.DECLARED            # Pythia's own declaration, trusted as in Pythia
        names = function.__globals__
        held = dict(zip(function.__code__.co_freevars, function.__closure__ or ())) if inputs else {}
        if held:                              # names of the function around it are looked up like globals
            names = {**names, **{name: cell.cell_contents for name, cell in held.items()}}
        given, kinds = known_inside(node, function, told) if inputs else (None, {})
        read = Function(node, names, active=active, given=given, kinds=kinds)
    except (OSError, SyntaxError, TypeError, ValueError, Unsupported):
        return None
    if not isinstance(node, ast.FunctionDef) or node.args.vararg or node.args.kwarg:
        return None
    if {"global " + name for name in held} & {o.split(".")[0] for o in {*read.changed, *read.returned}}:
        return None                           # it may change or return an object that it holds
    if inputs:                                # a list as a default value belongs to the function
        kept = {p.name for p in inspect.signature(function).parameters.values()
                if p.default is not p.empty and not isinstance(p.default, IMMUTABLE)}
        if {"argument " + name for name in kept} & {*read.changed, *read.returned}:
            return None
    changed, shared = set(), set()
    for position, name in enumerate(read.parameters):
        if "argument " + name in read.changed:
            changed |= {position, name}
        if "argument " + name in read.returned:
            shared |= {position, name}
    checks = set()
    for place, operation in read.checks:
        name, dot, inside = place.partition(".")
        checks.add((read.parameters.index(name), name, dot + inside, operation))
    return Effect(frozenset(changed), frozenset(shared), checks=frozenset(checks), random=bool(read.random),
                  python_random=bool(read.python_random), global_names=frozenset(read.globals_changed),
                  harmless=effects.harmless_note(node.returns) or read.results <= read.harmless)


# ---------------------------------------------------------------- the choice

@dataclass
class Choice:
    save: list          # what Pythia 1.5 saves
    last: list          # the part of `save` that is needed only when no updates are left
    locals: list        # what the paper's Locals baseline saves: every assigned local, no arguments
    changed: list       # arguments, and names made before the loop, whose contents the loop may change.
                        # NUMPY_RANDOM stands for NumPy's global random generator. A pair (expression, operation)
                        # is a condition: see `may_change` in persist.py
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


def always_the_same(node, loop, values):
    """The names in `values` that have this value wherever they are read: arguments that are not assigned,
    and names that are assigned only before the loop, outside of any other loop, and read only after that."""
    places, reads = {}, {}
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            reads.setdefault(n.id, []).append(n.lineno)
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            places.setdefault(n.id, []).append(n)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n is not node:
            places.setdefault(n.name, []).append(n)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            places.setdefault(n.name, []).append(n)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for alias in n.names:
                places.setdefault((alias.asname or alias.name).split(".")[0], []).append(n)
    parameters = {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}
    repeated = {id(n) for part in ast.walk(node)
                if isinstance(part, (ast.For, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp))
                for n in ast.walk(part)}
    return {name: value for name, value in values.items()
            if name in parameters and name not in places
            or name not in parameters and name in places and not any(id(n) in repeated for n in places[name])
            and max(n.end_lineno for n in places[name]) < min([loop.lineno, *reads.get(name, ())])}


def choose(source, names, function, line, values=None):
    """What to save for the loop at `line` of `function`. `names` are the module's globals. `values` are
    the values of the local names when the loop starts, for the version "inputs"."""
    tree = ast.parse(source)
    node = definition(tree, function)
    loops = [n for n in ast.walk(node) if isinstance(n, ast.For) and n.lineno == line] if node else []
    if len(loops) != 1:
        raise Unsupported(f"no `for` loop at line {line} of {function}")
    loop, = loops
    code = compiled(compile(source, "<source>", "exec", dont_inherit=True), function)
    read = Function(node, names, loop, given=None if values is None else always_the_same(node, loop, values))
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
    changed += [PYTHON_RANDOM] * ("loop" in read.python_random)
    changed += sorted(read.checks)
    outside = sorted(name for name, regions in read.globals_changed.items() if "loop" in regions)
    if outside:
        warnings.warn(f"the loop at line {line} of {function} changes global variables, which are not saved: "
                      f"{', '.join(outside)}. The result after a crash can be wrong.", stacklevel=2)
    return Choice(sorted(save), sorted(save - always), sorted(assigned - set(read.parameters)), changed, sorted(needed), sorted(read.unknown))


def in_loop_changes(read):
    return {o for o, regions in read.changed.items() if "loop" in regions}
