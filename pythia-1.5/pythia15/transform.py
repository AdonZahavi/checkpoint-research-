"""Write the checkpointing version of a source file, and use it in place of a library function."""
import ast
import importlib
import inspect
from pathlib import Path

from . import inputs, persist, strict
from .analysis import Unsupported, choose, compiled, definition

PREFIX = "pythia_"


def marked_line(source, function):
    """The line of the loop marked `# type: int` in `function`, as in Pythia."""
    node = definition(ast.parse(source, type_comments=True), function)
    lines = [n.lineno for n in ast.walk(node) if isinstance(n, ast.For) and n.type_comment]
    if len(lines) != 1:
        raise Unsupported(f"{function} has {len(lines)} marked loops, expected one")
    return lines[0]


def instrument(source, function, line, names, changed=(), last=(), version="static"):
    """The source with the loop at `line` saving `names`, and the contents of the `changed` arguments.

    `version` is "static"; "inputs", which reads the loop once more when it starts, with the functions
    and types that it was given; or "strict", which saves what the original saves, with the original's code."""
    if version == "strict":
        return strict.instrument(source, function, line, [n for n in names if n not in last])
    loader = f"{PREFIX}inputs.Loader({PREFIX}source, globals(), " if version == "inputs" else f"{PREFIX}persist.Loader("
    tree = ast.parse(source)
    node = definition(tree, function)
    arguments = node.args
    parameters = [a.arg for a in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                                  *filter(None, [arguments.vararg, arguments.kwarg])]]

    class Wrap(ast.NodeTransformer):
        def visit_For(self, loop):
            if loop.lineno != line:
                return self.generic_visit(loop)
            lines = [f"with {loader}__file__, {f'{function}:{line}'!r}, locals(), "
                     f"{tuple(parameters)!r}, {tuple(names)!r}, {tuple(changed)!r}, {tuple(last)!r}) as {PREFIX}saver:"]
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
    first = int(ast.get_docstring(node) is not None)
    node.body.insert(first, ast.parse(f"{persist.CALL} = {PREFIX}persist.call(locals())").body[0])
    after = 0                                 # keep a docstring and __future__ imports first
    for k, statement in enumerate(tree.body):
        if (k == 0 and ast.get_docstring(tree) is not None
                or isinstance(statement, ast.ImportFrom) and statement.module == "__future__"):
            after = k + 1
    if version == "inputs":
        tree.body.insert(after, ast.parse(f"{PREFIX}source = {source!r}").body[0])
        tree.body.insert(after, ast.parse(f"from pythia15 import inputs as {PREFIX}inputs").body[0])
    tree.body.insert(after, ast.parse(f"from pythia15 import persist as {PREFIX}persist").body[0])
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def find(module, function):
    """The Python function behind "function" or "Class.method", below any decorators."""
    owner = module
    for part in function.split("."):
        owner = inspect.getattr_static(owner, part)
        owner = getattr(owner, "__func__", getattr(owner, "fget", None) or owner)    # static, class, property
    return inspect.unwrap(owner)


def checkpoint(module_name, function, line=None, folder=".", save=None, version="static"):
    """Make the installed library use a checkpointing version of `function`, in this process only.

    `function` is "name" or "Class.name". The library's files are not changed. The generated file is
    written to `folder`, for reading. The function object stays the same and gets the new code, so every
    class and every module that already uses it does too. `save` overrides the choice of Pythia 1.5 and
    is used by the experiments. The result is the function and the names it saves."""
    module = importlib.import_module(module_name)
    source = inspect.getsource(module)
    line = line or marked_line(source, function)
    changed = last = ()
    if save is None:
        choice = choose(source, vars(module), function, line)
        save, changed, last = choice.save, choice.changed, choice.last
    path = Path(folder) / f"{module_name}.{function}.py"
    path.write_text(instrument(source, function, line, save, changed, last, version), encoding="utf-8")
    code = compiled(compile(path.read_text(encoding="utf-8"), str(path), "exec", dont_inherit=True), function)
    target = find(module, function)
    if code.co_freevars != target.__code__.co_freevars:
        raise Unsupported(f"{function} uses other names from outside after the change")
    setattr(module, f"{PREFIX}persist", persist)
    setattr(module, f"{PREFIX}inputs", inputs)
    setattr(module, f"{PREFIX}source", source)
    if version == "strict":
        setattr(module, strict.PERSIST, strict.original_persist())
    target.__code__ = code
    return target, save
