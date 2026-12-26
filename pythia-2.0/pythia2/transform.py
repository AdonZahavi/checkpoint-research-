"""Stage 1 and the bridge to stage 2.

Stage 1 is the original Pythia, called unchanged: its static analysis picks the variables a
restart needs. This module then points the generated program at the Pythia 2.0 runtime and
records which of those variables are weights.
"""
import ast
import pathlib


def generated(tree, function):
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
    loop, = [n for n in ast.walk(fn) if isinstance(n, ast.For) and isinstance(n.iter, ast.Call)
             and ast.unparse(n.iter.func) == "transaction.iterate"]
    commit, = [n for n in ast.walk(loop) if isinstance(n, ast.Call)
               and ast.unparse(n.func) == "transaction.commit"]
    loader, = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
               and ast.unparse(n.func) == "persist.Loader"]
    return loop, [a.id for a in commit.args], loader


def suggest_weights(loop, names):
    """Checkpointed variables whose only assignment in the loop is `v = v - ...`.

    A suggestion only. The pattern also fits things that are not weights (a residual, a countdown),
    and training does not repair those, so the programmer confirms the list.
    """
    writes = {n: [] for n in names}
    for node in ast.walk(loop):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in writes:
            writes[node.id].append(node)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            root = node.value
            while isinstance(root, (ast.Subscript, ast.Attribute)):
                root = root.value
            if isinstance(root, ast.Name) and root.id in writes:
                writes[root.id].append(node)
    steps = set()
    for node in ast.walk(loop):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.Sub)
                and isinstance(node.value.left, ast.Name) and node.value.left.id == node.targets[0].id):
            steps.add(node.targets[0].id)
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Sub) and isinstance(node.target, ast.Name):
            steps.add(node.target.id)
    return [n for n in names if n in steps and len(writes[n]) == 1]


def leaves_early(loop):
    """A `break` of this loop, or a `return` inside it."""
    def search(nodes, inner):
        for node in nodes:
            if isinstance(node, ast.Return) or (isinstance(node, ast.Break) and not inner):
                return True
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            if search(ast.iter_child_nodes(node), inner or isinstance(node, (ast.For, ast.While))):
                return True
        return False
    return search(loop.body, False)


def instrument(path, weights, function="run", runtime="persist"):
    """The Pythia 2.0 version of a program. weights: {weight: [variables saved with it]}.
    runtime: "persist" chooses single weights, "blocks" chooses blocks of neighbouring weights."""
    from instrument import generate_instrumented_file_text  # the original Pythia

    tree = ast.parse(generate_instrumented_file_text("analyze", pathlib.Path(path), function))
    loop, names, loader = generated(tree, function)
    missing = [n for w, f in weights.items() for n in (w, *f) if n not in names]
    if missing:
        raise ValueError(f"not checkpointed by Pythia: {missing}; it selected {names}")
    if leaves_early(loop):
        raise ValueError("the loop can end early, so its last checkpoint cannot be made exact")
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "checkpoint":
            node.module = "pythia2"
            node.names = [ast.alias(runtime, "persist" if runtime != "persist" else None)]
    loader.keywords += [ast.keyword("names", ast.parse(repr(names), mode="eval").body),
                        ast.keyword("weights", ast.parse(repr(weights), mode="eval").body)]
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def candidates(path, function="run"):
    from instrument import generate_instrumented_file_text

    tree = ast.parse(generate_instrumented_file_text("analyze", pathlib.Path(path), function))
    loop, names, _ = generated(tree, function)
    return names, suggest_weights(loop, names)
