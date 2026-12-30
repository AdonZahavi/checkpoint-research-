from __future__ import annotations as _

import ast
import pathlib
import types
import typing
from typing import Callable

import black

from checkpoint.fixes import FIXES


def annotated_for_labels(node: ast.FunctionDef) -> frozenset[int]:
    return frozenset(
        n.lineno for n in ast.walk(node) if isinstance(n, ast.For) and n.type_comment
    )


class Parser:
    filename: pathlib.Path

    def __init__(self, filename: pathlib.Path) -> None:
        self.filename = filename

    def parse(self, source: str) -> ast.Module:
        return ast.parse(
            source, type_comments=True, filename=self.filename, feature_version=(3, 12)
        )

    def parse_statement(self, source: str) -> ast.stmt:
        stmt = self.parse(source).body[0]
        assert isinstance(stmt, ast.stmt)
        return stmt

    def parse_expression(self, source: str) -> ast.expr:
        stmt = self.parse(source).body[0]
        assert isinstance(stmt, ast.Expr)
        return stmt.value

    def iterate_purified_functions(
        self, node: ast.Module
    ) -> typing.Iterator[ast.FunctionDef]:
        for node in node.body:
            if isinstance(node, ast.FunctionDef):
                for defaults in [node.args.defaults, node.args.kw_defaults]:
                    for i, v in enumerate(defaults):
                        v = ast.literal_eval(v)
                        defaults[i] = self.parse_expression(repr(v))
                yield node


class Saved(set[str]):
    """The variables to save. `added`: those that only fixes 2 and 3 save and that can share an
    object, and if the loop may change their content. `shared`: they may share an object with
    the other variables. `keep_last`: see `persist.Loader`."""

    def __init__(
        self,
        names: set[str],
        added: dict[str, bool],
        shared: bool,
        keep_last: typing.Optional[bool] = None,
    ) -> None:
        super().__init__(names)
        self.keep_last = keep_last
        self.added = added
        self.shared = shared


def make_assign(variables: typing.Iterable[str], value: ast.expr):
    return ast.Assign(
        targets=[
            ast.List(
                elts=[ast.Name(id=x, ctx=ast.Store()) for x in variables],
                ctx=ast.Store(),
            )
        ],
        value=value,
    )


def unassigned_parameters(function: ast.FunctionDef) -> tuple[str, ...]:
    """The parameters that always hold the object that the caller gave."""
    assigned = {
        n.id
        for n in ast.walk(function)
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)
    }
    names = [n.arg for n in ast.walk(function.args) if isinstance(n, ast.arg)]
    return tuple(name for name in names if name not in assigned)


def names_with_value(function: ast.FunctionDef) -> dict[int, set[str]]:
    """For every loop, by line: the variables that surely have a value at the end of its
    body. Anything this simple check does not understand counts as "maybe not"."""
    at_end: dict[int, set[str]] = {}

    def targets(node: ast.AST) -> set[str]:
        return {
            n.id
            for n in ast.walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }

    def after(body: list[ast.stmt], known: set[str]) -> typing.Optional[set[str]]:
        """The variables with a value after `body`; None if its end is never reached."""
        for stmt in body:
            match stmt:
                case ast.Assign():
                    known = known.union(*(targets(t) for t in stmt.targets))
                case ast.AnnAssign(value=ast.expr()):
                    known = known | targets(stmt.target)
                case ast.If():
                    ends = [after(stmt.body, known), after(stmt.orelse, known)]
                    ends = [end for end in ends if end is not None]
                    if not ends:
                        return None
                    known = set.intersection(*ends)
                case ast.For():
                    end = after(stmt.body, known | targets(stmt.target))
                    at_end[stmt.lineno] = end or set()
                case ast.While():
                    after(stmt.body, known)
                case ast.Return() | ast.Raise() | ast.Break() | ast.Continue():
                    return None
        return known

    after(
        function.body,
        {node.arg for node in ast.walk(function.args) if isinstance(node, ast.arg)},
    )
    deleted = {
        n.id
        for n in ast.walk(function)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Del)
    }
    return {line: names - deleted for line, names in at_end.items()}


def make_for(
    for_loop: ast.For,
    filename: pathlib.Path,
    _dirty: set[str],
    maybe_unbound: typing.Container[str] = (),
    added: typing.Mapping[str, bool] = types.MappingProxyType({}),
    shared: bool = False,
    inputs: tuple[str, ...] = (),
    keep_last: typing.Optional[bool] = None,
) -> ast.With:
    # The variables that only fixes 2 and 3 save come last; see checkpoint/links.py.
    dirty = (*sorted(_dirty - set(added)), *sorted(added))
    links = ""
    if added:
        links = f", added={ {x: added[x] for x in sorted(added)} }, shared={shared}, inputs={inputs}"
    if 1 in FIXES and (keep_last or added and keep_last is not None):
        links += f", keep_last={keep_last}"
    parse_expression = Parser(filename).parse_expression
    parse_statement = Parser(filename).parse_statement
    saved = [
        f'locals().get("{x}", persist.UNBOUND)' if x in maybe_unbound else x
        for x in dirty
    ]
    iter = ast.Call(
        func=ast.Attribute(
            value=ast.Name(id="transaction", ctx=ast.Load()),
            attr="iterate",
            ctx=ast.Load(),
        ),
        args=[for_loop.iter],
        keywords=[],
    )

    for_loop = ast.For(
        target=for_loop.target,
        iter=iter,
        body=[
            *for_loop.body,
            ast.Expr(parse_expression(f'transaction.commit({", ".join(saved)})')),
        ],
        orelse=for_loop.orelse,
        type_comment=for_loop.type_comment,
        lineno=for_loop.lineno,
        col_offset=for_loop.col_offset,
    )

    res = ast.With(
        items=[
            ast.withitem(
                context_expr=parse_expression(
                    f"persist.Loader(__file__, locals(){links})"
                ),
                optional_vars=ast.Name(id="transaction", ctx=ast.Store()),
            )
        ],
        body=[
            ast.If(
                test=parse_expression("transaction"),
                body=[
                    make_assign(dirty, parse_expression("transaction.move()")),
                    *(
                        parse_statement(f"if {x} is persist.UNBOUND:\n    del {x}")
                        for x in dirty
                        if x in maybe_unbound
                    ),
                ],
                orelse=[],
            ),
            for_loop,
        ],
    )
    return res


class VariableFinder(ast.NodeVisitor):
    def __init__(self, with_args: bool) -> None:
        self.dirty_map: dict[str, dict[int, set[str]]] = {}
        self.with_args = with_args

    def visit_FunctionDef(self, func: ast.FunctionDef) -> None:
        dirty = {node.arg for node in ast.walk(func.args) if isinstance(node, ast.arg)}
        dirty |= {
            node.id
            for node in ast.walk(func)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        if not self.with_args:
            dirty -= {
                node.arg for node in ast.walk(func.args) if isinstance(node, ast.arg)
            }
        self.dirty_map[func.name] = {
            node.lineno: dirty
            for node in ast.walk(func)
            if isinstance(node, ast.For) and node.type_comment
        }


class DirtyTransformer(ast.NodeTransformer):
    def __init__(
        self,
        filename: pathlib.Path,
        dirty_per_line: dict[int, set[str]],
        with_value: typing.Optional[dict[int, set[str]]] = None,
        inputs: tuple[str, ...] = (),
    ) -> None:
        self.inputs = inputs
        self.filename = filename
        self.dirty_per_line = dirty_per_line
        self.with_value = with_value

    def visit_For(self, for_loop: ast.For) -> ast.With | ast.For:
        for_loop = typing.cast(ast.For, self.generic_visit(for_loop))
        assert isinstance(for_loop, ast.For)
        if not for_loop.type_comment:
            return for_loop
        dirty = self.dirty_per_line[for_loop.lineno]
        maybe_unbound = (
            set()
            if self.with_value is None
            else dirty - self.with_value.get(for_loop.lineno, set())
        )
        saved = dirty if isinstance(dirty, Saved) else Saved(dirty, {}, False)
        return make_for(
            for_loop,
            self.filename,
            dirty,
            maybe_unbound,
            saved.added,
            saved.shared,
            self.inputs,
            saved.keep_last,
        )


class Compiler(ast.NodeTransformer):
    def __init__(
        self,
        filename: pathlib.Path,
        dirty_map: dict[str, dict[int, set[str]]],
        parser: Parser,
        naive: bool = False,
    ) -> None:
        self.filename = filename
        self.dirty_map = dirty_map
        self.parser = parser
        self.naive = naive

    def visit_Module(self, node: ast.Module) -> ast.Module:
        tree = typing.cast(ast.Module, self.generic_visit(node))
        import_stmt = self.parser.parse_statement("from checkpoint import persist")
        res = ast.Module(body=[import_stmt, *tree.body], type_ignores=tree.type_ignores)
        return res

    def visit_FunctionDef(self, function: ast.FunctionDef) -> ast.FunctionDef:
        dirty = self.dirty_map.get(function.name)
        if not dirty:
            return function
        # Fixes 2 and 3 can save a variable that has no value yet at the first saves.
        with_value = (
            names_with_value(function) if {2, 3} & FIXES and not self.naive else None
        )
        res = DirtyTransformer(
            self.filename, dirty, with_value, unassigned_parameters(function)
        ).visit(function)
        assert isinstance(res, ast.FunctionDef)
        if self.naive:
            locals = tuple(sorted(set.union(*dirty.values())))
            initialize = make_assign(
                locals, self.parser.parse_expression(f"(None,)*{len(locals)}")
            )
            # skip docstring, should work most of the time
            res.body.insert(1, initialize)
        return res


def transform(
    filename: pathlib.Path, dirty_map: typing.Optional[dict[str, dict[int, set[str]]]]
) -> str:
    parser = Parser(filename)

    with open(filename, encoding="utf-8") as f:
        source = f.read()
    tree = parser.parse(source)

    naive = dirty_map is None
    if naive:
        finder = VariableFinder(with_args=False)
        finder.visit(tree)
        dirty_map = finder.dirty_map

    tree = Compiler(filename, dirty_map, parser, naive=naive).visit(tree)
    tree = ast.fix_missing_locations(tree)
    res = ast.unparse(tree)
    return black.format_str(res, mode=black.FileMode())


type Maker = Callable[[ast.For], ast.stmt]


def make_for_tcp(tag: str, filename: pathlib.Path) -> Maker:
    def maker(for_loop: ast.For) -> ast.With:
        parse_expression = Parser(filename).parse_expression
        iter = ast.Call(
            func=parse_expression(f"client.iterate"),
            args=[for_loop.iter],
            keywords=[],
        )

        for_loop = ast.For(
            target=for_loop.target,
            iter=iter,
            body=[
                *for_loop.body,
                ast.Expr(parse_expression(f"client.commit()")),
            ],
            orelse=for_loop.orelse,
            type_comment=for_loop.type_comment,
            lineno=for_loop.lineno,
            col_offset=for_loop.col_offset,
        )

        res = ast.With(
            items=[
                ast.withitem(
                    context_expr=parse_expression(f'persist.SimpleTcpClient("{tag}")'),
                    optional_vars=ast.Name(id="client", ctx=ast.Store()),
                )
            ],
            body=[
                for_loop,
            ],
        )
        return res

    return maker


def make_coredump(tag: str, filename: pathlib.Path) -> Maker:
    def maker(for_loop: ast.For) -> ast.For:
        parse_expression = Parser(filename).parse_expression
        res = ast.With(
            items=[
                ast.withitem(
                    context_expr=parse_expression(f"persist.snapshotter('{tag}')"),
                    optional_vars=ast.Name(id="self_coredump", ctx=ast.Store()),
                )
            ],
            body=[
                ast.For(
                    target=for_loop.target,
                    iter=for_loop.iter,
                    body=[
                        ast.Expr(parse_expression(f"self_coredump()")),
                        *for_loop.body,
                    ],
                    orelse=for_loop.orelse,
                    type_comment=for_loop.type_comment,
                    lineno=for_loop.lineno,
                    col_offset=for_loop.col_offset,
                ),
            ],
        )
        return res

    return maker


class SimpleTransformer(ast.NodeTransformer):
    def __init__(self, maker: Maker) -> None:
        self.maker = maker

    def visit_For(self, for_loop: ast.For) -> ast.stmt:
        for_loop = typing.cast(ast.For, self.generic_visit(for_loop))
        assert isinstance(for_loop, ast.For)
        if not for_loop.type_comment:
            return for_loop
        return self.maker(for_loop)


class SimpleCompiler(ast.NodeTransformer):
    def __init__(self, for_maker: Maker, function_name: str, parser: Parser) -> None:
        self.for_maker = for_maker
        self.function_name = function_name
        self.parser = parser

    def visit_Module(self, node: ast.Module) -> ast.Module:
        tree = typing.cast(ast.Module, self.generic_visit(node))
        import_stmt = self.parser.parse_statement("from checkpoint import persist")
        res = ast.Module(body=[import_stmt, *tree.body], type_ignores=tree.type_ignores)
        return res

    def visit_FunctionDef(self, function: ast.FunctionDef) -> ast.FunctionDef:
        if function.name != self.function_name:
            return function
        res = SimpleTransformer(self.for_maker).visit(function)
        assert isinstance(res, ast.FunctionDef)
        return res


def generate_simple(filename: pathlib.Path, function_name: str, maker: Maker) -> str:
    parser = Parser(filename)

    with open(filename, encoding="utf-8") as f:
        source = f.read()
    tree = parser.parse(source)

    tree = SimpleCompiler(maker, function_name, parser).visit(tree)
    tree = ast.fix_missing_locations(tree)
    res = ast.unparse(tree)
    return black.format_str(res, mode=black.FileMode())


def tcp_client(tag: str, filename: pathlib.Path, function_name: str) -> str:
    return generate_simple(filename, function_name, make_for_tcp(tag, filename))


def coredump(tag: str, filename: pathlib.Path, function_name: str) -> str:
    return generate_simple(filename, function_name, make_coredump(tag, filename))
