"""Version "strict": save what the original Pythia saves, with the original's own run-time code.

The generated `with` statement is the one of the original (`make_for` in pythia/ast_transform.py), and
`Loader` is imported from an unchanged copy of the original, in the folder ORIGINAL_PYTHIA. The names are those
that the loop may change and that are needed at the start of its body, as in the original's code. So a name that is
needed only after the last update is missing, and an argument is not restored in the caller's own object.
New is only that library code can be read.
"""
import ast
import os
import sys
import types

from .analysis import Unsupported, definition

PERSIST = "pythia_original_persist"


def original_persist():
    """The original's run-time part. Its process-memory tool needs a compiled file and is not used."""
    folder = os.environ.get("ORIGINAL_PYTHIA")
    if not folder:
        raise Unsupported("set ORIGINAL_PYTHIA to the folder of an unchanged copy of Pythia")
    if folder not in sys.path:
        sys.path.append(folder)
    tool = sys.modules["checkpoint.homegrown_snapshot"] = types.SimpleNamespace(make_snapshotter=lambda step: None)
    import checkpoint
    checkpoint.homegrown_snapshot = tool
    from checkpoint import persist
    return persist


def instrument(source, function, line, names):
    tree = ast.parse(source)

    class Wrap(ast.NodeTransformer):
        def visit_For(self, loop):
            if loop.lineno != line:
                return self.generic_visit(loop)
            block = ast.parse(f"with {PERSIST}.Loader(__file__, locals()) as transaction:\n"
                              f"    if transaction:\n        [{', '.join(names)}] = transaction.move()\n"
                              "    for _ in transaction.iterate(0):\n        pass").body[0]
            new = block.body[-1]
            new.target, new.iter.args, new.orelse = loop.target, [loop.iter], loop.orelse
            new.body = [*loop.body, ast.parse(f"transaction.commit({', '.join(names)})").body[0]]
            return block

    Wrap().visit(definition(tree, function))
    first = 0
    for k, statement in enumerate(tree.body):
        if (k == 0 and ast.get_docstring(tree) is not None
                or isinstance(statement, ast.ImportFrom) and statement.module == "__future__"):
            first = k + 1
    tree.body[first:first] = ast.parse(f"from pythia15 import strict as pythia_strict\n"
                                       f"{PERSIST} = pythia_strict.original_persist()").body
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"
