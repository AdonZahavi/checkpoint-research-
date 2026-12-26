"""Write the checkpointing version of a source file, and use it in place of a library function."""
import ast
import importlib
import importlib.util
import inspect
from pathlib import Path
import sys

from .analysis import Unsupported, choose

PREFIX = "pythia_"


def marked_line(source, function):
    """The line of the loop marked `# type: int` in `function`, as in Pythia."""
    node = next(n for n in ast.parse(source, type_comments=True).body
                if isinstance(n, ast.FunctionDef) and n.name == function)
    lines = [n.lineno for n in ast.walk(node) if isinstance(n, ast.For) and n.type_comment]
    if len(lines) != 1:
        raise Unsupported(f"{function} has {len(lines)} marked loops, expected one")
    return lines[0]


def instrument(source, function, line, names, changed=(), last=()):
    """The source with the loop at `line` saving `names`, and the contents of the `changed` arguments."""
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
    arguments = node.args
    parameters = [a.arg for a in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                                  *filter(None, [arguments.vararg, arguments.kwarg])]]

    class Wrap(ast.NodeTransformer):
        def visit_For(self, loop):
            if loop.lineno != line:
                return self.generic_visit(loop)
            lines = [f"with {PREFIX}persist.Loader(__file__, locals(), {tuple(parameters)!r}, "
                     f"{tuple(names)!r}, {tuple(changed)!r}, {tuple(last)!r}) as {PREFIX}saver:"]
            if names:
                lines += [f"    if {PREFIX}saver:", f"        ({', '.join(names)},) = {PREFIX}saver.move()"]
                for name in names:
                    lines += [f"        if {name} is {PREFIX}persist.UNBOUND:", f"            del {name}"]
            lines += [f"    for _ in {PREFIX}saver.iterate(0):", "        pass"]
            block = ast.parse("\n".join(lines)).body[0]
            new = block.body[-1]
            new.target, new.iter.args = loop.target, [loop.iter]
            new.body = [*loop.body, ast.parse(f"{PREFIX}saver.commit(locals())").body[0]]
            new.orelse = loop.orelse
            return block

    Wrap().visit(node)
    after = 0                                 # keep a docstring and __future__ imports first
    for k, statement in enumerate(tree.body):
        if (k == 0 and ast.get_docstring(tree) is not None
                or isinstance(statement, ast.ImportFrom) and statement.module == "__future__"):
            after = k + 1
    tree.body.insert(after, ast.parse(f"from pythia15 import persist as {PREFIX}persist").body[0])
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def load(path, like):
    """Run a generated file as if it were the module `like`, so that relative imports work."""
    spec = importlib.util.spec_from_file_location(f"{like.__name__}_pythia15", path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = like.__package__
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def checkpoint(module_name, function, line=None, folder=".", save=None):
    """Make the installed library use a checkpointing version of `function`, in this process only.

    The library's files are not changed. The generated file is written to `folder`. `save`
    overrides the choice of Pythia 1.5 and is used by the experiments."""
    module = importlib.import_module(module_name)
    source = inspect.getsource(module)
    line = line or marked_line(source, function)
    changed = last = ()
    if save is None:
        choice = choose(source, vars(module), function, line)
        save, changed, last = choice.save, choice.changed, choice.last
    path = Path(folder) / f"{module_name}.{function}.py"
    path.write_text(instrument(source, function, line, save, changed, last), encoding="utf-8")
    replacement = getattr(load(path, module), function)
    setattr(module, function, replacement)
    return replacement, save
