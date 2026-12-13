"""Generate paired source layouts from the original equations without changing Pythia."""
import ast
from pathlib import Path
from textwrap import dedent, indent

LAB = Path(__file__).resolve().parent
STATE = {"gradient": ["theta"], "momentum": ["theta", "velocity"], "forest": ["trees"],
         "gmm": ["weights", "means", "variances"],
         "mlp": ["hidden_weights", "output_weights", "hidden_bias", "output_bias"]}


def variants(model):
    folder = LAB.parent / "linear-regression-lab" if model in ("gradient", "momentum") else LAB
    source = (folder / f"{model}.py").read_text()
    yield "named", source, STATE[model]
    if model in ("gradient", "momentum"):
        before = "        residual = np.dot(design, theta) - target\n        gradient = np.dot(design.T, residual) / target.size\n"
        assert before in source
        compact = source.replace(before, "").replace(
            " * gradient" if model == "gradient" else " + gradient",
            (" * " if model == "gradient" else " + ") +
            "(np.dot(design.T, np.dot(design, theta) - target) / target.size)")
        yield "inline", compact, STATE[model]
    elif model == "forest":
        named = "tree = fit_tree(x, y, seeds, step, depth)\n        trees.append(tree)"
        assert named in source
        yield "inline", source.replace(named, "trees.append(fit_tree(x, y, seeds, step, depth))"), STATE[model]
        # Same CART and bootstrap draws. The vector is now local to the marked loop.
        begin = source.index("@new")
        cut = source.index("    tree = DecisionTreeClassifier")
        helper = source[begin:cut].replace("def fit_tree(x: np.ndarray, y: np.ndarray, seeds: np.ndarray, step: int, depth: int)",
                                          "def bootstrap(y: np.ndarray, seeds: np.ndarray, step: int)")
        helper += "    return np.bincount(draws, minlength=rows)\n\n\n"
        helper += "@new\ndef fit_weighted(x: np.ndarray, y: np.ndarray, seeds: np.ndarray, step: int, depth: int, counts: np.ndarray) -> np.ndarray:\n    seed = int(seeds[step])\n"
        exposed = source[:begin] + helper + source[cut:].replace("sample_weight=np.bincount(draws, minlength=rows)", "sample_weight=counts")
        yield "exposed_bootstrap", exposed.replace(named, "counts = bootstrap(y, seeds, step)\n        trees.append(fit_weighted(x, y, seeds, step, depth, counts))"), STATE[model]
    else:
        # Lift the existing update equations verbatim, preserving operation order.
        lines = source.splitlines()
        run = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "run")
        loop = next(n for n in run.body if isinstance(n, ast.For))
        body = dedent("\n".join(lines[loop.lineno:loop.end_lineno]))
        names = STATE[model]
        state = ", ".join(names)
        inputs = ["x"] if model == "gmm" else ["x", "y", "rate"]
        types = {n: ("float" if n == "rate" else "np.ndarray") for n in inputs + names}
        sig = ", ".join(f"{n}: {types[n]}" for n in inputs + names)
        result_type = "tuple[" + ", ".join(["np.ndarray"] * len(names)) + "]"
        helper = f"@new\ndef one_step({sig}) -> {result_type}:\n" + indent(body, "    ") + f"\n    return {state}\n\n"
        before_run = "\n".join(lines[:run.lineno-1]) + "\n"
        prefix = "\n".join(lines[run.lineno-1:loop.lineno-1]) + "\n"
        loop_line = lines[loop.lineno-1]
        suffix = "\n".join(lines[loop.end_lineno:]) + "\n"
        args = ", ".join(inputs + names)
        yield "tuple_step", before_run + helper + prefix + loop_line + f"\n        {state} = one_step({args})\n" + suffix, names

        # A distinct, explicit workaround for homogeneous float64 arrays. The whole
        # vector is saved. The harness unpacks the returned vector for equality checks.
        if model == "gmm":
            unpack = "d = x.shape[1]\nk = state.size // (1 + 2 * d)\nweights = state[:k]\nmeans = state[k:k+k*d].reshape(k, d)\nvariances = state[k+k*d:].reshape(k, d)"
        else:
            unpack = "d = x.shape[1]\nh = (state.size - 1) // (d + 2)\nhidden_weights = state[:d*h].reshape(d, h)\noutput_weights = state[d*h:d*h+h].reshape(h, 1)\nhidden_bias = state[d*h+h:d*h+2*h]\noutput_bias = state[-1:]"
        parts = ", ".join(n+".ravel()" for n in names)
        pack_sig = ", ".join(n+": np.ndarray" for n in names)
        pack = f"@new\ndef pack({pack_sig}) -> np.ndarray:\n    return np.concatenate(({parts}))\n\n"
        sig = ", ".join(n+": "+types[n] for n in inputs)
        packed_step = f"@new\ndef packed_step({sig}, state: np.ndarray) -> np.ndarray:\n" + indent(unpack+"\n"+body+"\nreturn pack("+state+")", "    ")+"\n\n"
        prefix = prefix.replace("-> "+result_type, "-> np.ndarray")
        prefix = prefix[:prefix.index("    "+names[0]+" =")]
        initial = ("initial_weights, initial_means, initial_variances" if model == "gmm" else
                   "initial_hidden, initial_output, np.zeros(initial_hidden.shape[1]), np.zeros(1)")
        packed = before_run + pack + packed_step + prefix + f"    state = pack({initial})\n" + loop_line + "\n        state = packed_step("+", ".join(inputs)+", state)\n    return state\n"
        yield "packed_step", packed, ["state"]
