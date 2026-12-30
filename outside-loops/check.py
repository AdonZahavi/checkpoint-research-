"""Does the pinned Pythia accept 16 scikit-learn training loops exactly as published?

    python check.py PYTHIA_DIR SKLEARN_SDIST [--out results/as-written.json]

PYTHIA_DIR is a checkout of revision 7105170 and SKLEARN_SDIST is scikit_learn-1.5.0.tar.gz from
PyPI. Both are only read. The only change to scikit-learn's code is the `# type: int` marker on the
loop to checkpoint, made in a temporary copy. The script analyzes code and never trains anything.

Parts of the output:
  controls    programs from this repository whose generated file must match the stored one
  loops       the 16 loops. `whole_file` is the as-written result. `function_only` is a diagnosis:
              the same unchanged function (without its decorator, if any) and the file's imports,
              without the rest of the file
  probes      a program Pythia accepts, with one feature added at a time
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
import traceback
import warnings

REPO = Path(__file__).resolve().parent.parent
SDIST_SHA256 = "789e3db01c750ed6d496fa2db7d50637857b451e57bcae863bff707c1247bef7"
# Git's own hashes of the files that decide the outcome, at revision 7105170.
PYTHIA_BLOBS = "6c583abd46aef6283a64f60f40cb7c8e"
MARKER = "  # type: int"
ITERATION_NAME = re.compile(r"iter|epoch|n_estimators|n_stages|n_steps|n_boost", re.I)

# The frozen list (26 December 2026), in file order. The rule below must find exactly these.
FROZEN = [
    ("cluster/_affinity_propagation.py", 87, "_affinity_propagation"),
    ("cluster/_bicluster.py", 54, "_bistochastic_normalize"),
    ("cluster/_kmeans.py", 554, "_kmeans_single_elkan"),
    ("cluster/_kmeans.py", 703, "_kmeans_single_lloyd"),
    ("covariance/_graph_lasso.py", 120, "_graphical_lasso"),
    ("cross_decomposition/_pls.py", 87, "_get_first_singular_vectors_power_method"),
    ("decomposition/_dict_learning.py", 608, "_dict_learning"),
    ("decomposition/_factor_analysis.py", 445, "_ortho_rotation"),
    ("decomposition/_fastica.py", 116, "_ica_par"),
    ("decomposition/_nmf.py", 500, "_fit_coordinate_descent"),
    ("decomposition/_nmf.py", 835, "_fit_multiplicative_update"),
    ("ensemble/_bagging.py", 127, "_parallel_build_estimators"),
    ("linear_model/_theil_sen.py", 121, "_spatial_median"),
    ("manifold/_mds.py", 126, "_smacof_single"),
    ("manifold/_t_sne.py", 398, "_gradient_descent"),
    ("utils/extmath.py", 339, "randomized_range_finder"),
]
CONTROLS = [
    ("linear-regression-lab/gradient.py", "linear-regression-lab/output/generated/gradient/analyze.py"),
    ("linear-regression-lab/momentum.py", "linear-regression-lab/output/generated/momentum/analyze.py"),
    ("model-lab/forest.py", "model-lab/output/generated/forest/analyze.py"),
    ("model-lab/gmm.py", "model-lab/output/generated/gmm/analyze.py"),
    ("model-lab/mlp.py", "model-lab/output/generated/mlp/analyze.py"),
]

BASE = '''import numpy as np
import warnings
from scipy import linalg


def run(design: np.ndarray, target: np.ndarray, updates: int, rate: float) -> np.ndarray:
    """Fit least squares."""
    theta = np.zeros(design.shape[1])
    for step in range(updates):  # type: int
        residual = np.dot(design, theta) - target
        gradient = np.dot(design.T, residual) / target.size
        theta = theta - rate * gradient
    return theta
'''
SIGNATURE = "def run(design: np.ndarray, target: np.ndarray, updates: int, rate: float) -> np.ndarray:"
UPDATE = "        theta = theta - rate * gradient\n"
HELPER = "\n\ndef helper({0}):\n    return a * 2.0\n"
# name: (text to replace, replacement), or a string added at the end of the file.
PROBES = {
    "unchanged": ("", ""),
    "no type annotations": (SIGNATURE, "def run(design, target, updates, rate):"),
    "keyword-only parameter without a default": ("updates: int, rate", "*, updates: int, rate"),
    "keyword-only parameter with a default": ("rate: float)", "*, rate: float = 0.1)"),
    "default value np.inf": ("rate: float)", "rate: float = np.inf)"),
    "f-string": (UPDATE, UPDATE + '        print(f"step {step}")\n'),
    "print with %": (UPDATE, UPDATE + '        print("step %d" % step)\n'),
    "break": (UPDATE, UPDATE + "        if step > 5:\n            break\n"),
    "break and for-else": (UPDATE, UPDATE + "        if step > 5:\n            break\n    else:\n        rate = 0.0\n"),
    "try/except": ("    theta = np.zeros(design.shape[1])\n",
                   "    try:\n        theta = np.zeros(design.shape[1])\n    except ValueError:\n        raise\n"),
    "with block": (UPDATE, "        with np.errstate(over='raise'):\n    " + UPDATE),
    "generator expression": (UPDATE, UPDATE + "        first = next(x for x in [1, 2])\n"),
    "call with **kwargs": (UPDATE, "        options = {'axis': 0}\n        total = np.sum(gradient, **options)\n" + UPDATE),
    "call with *args": (UPDATE, "        arguments = [gradient]\n        total = np.sum(*arguments)\n" + UPDATE),
    "locals()": (UPDATE, UPDATE + "        seen = locals()\n"),
    "library call without a type note (scipy)": (UPDATE, "        size = linalg.norm(gradient)\n" + UPDATE),
    "library call without a type note (np.sqrt)": (UPDATE, "        size = np.sqrt(gradient)\n" + UPDATE),
    "warnings.warn": (UPDATE, UPDATE + "        warnings.warn('slow')\n"),
    "in-place update of a local array": (UPDATE, "        theta -= rate * gradient\n"),
    "elsewhere in the file: unknown decorator": "\n\n@decorated\ndef helper(a: int) -> int:\n    return a\n",
    "elsewhere in the file: keyword-only parameter without a default": HELPER.format("*, a"),
    "elsewhere in the file: default value np.inf": HELPER.format("a=np.inf"),
    "elsewhere in the file: try statement": "\n\ntry:\n    import scipy\nexcept ImportError:\n    pass\n",
    "elsewhere in the file: for loop": "\n\nfor _ in range(2):\n    pass\n",
    "elsewhere in the file: class": "\n\nclass Model:\n    def fit(self, a, *, b):\n        return a\n",
}


def probe_source(change):
    if isinstance(change, str):
        return BASE + change
    old, new = change
    assert old in BASE
    return BASE.replace(old, new, 1) if old else BASE


def find_loops(package):
    """The published selection rule, applied to every non-test, non-bundled file."""
    def outermost(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            if isinstance(child, (ast.For, ast.While)):
                yield child
            else:
                yield from outermost(child)

    for path in sorted(package.rglob("*.py")):
        name = path.relative_to(package).as_posix()
        if "/tests/" in "/" + name or name.startswith("externals"):
            continue
        for function in ast.parse(path.read_text(encoding="utf-8")).body:
            if not isinstance(function, ast.FunctionDef):
                continue
            for loop in outermost(function):
                if (isinstance(loop, ast.For) and isinstance(loop.iter, ast.Call)
                        and getattr(loop.iter.func, "id", "") == "range"
                        and ITERATION_NAME.search(ast.unparse(loop.iter))):
                    yield name, loop.lineno, function.name


def with_marker(source, line):
    lines = source.split("\n")
    assert lines[line - 1].rstrip().endswith(":") and "#" not in lines[line - 1]
    lines[line - 1] += MARKER
    return "\n".join(lines)


def only_function(source, name):
    """The unchanged text of one function, after the file's own top-level imports."""
    tree, lines = ast.parse(source), source.split("\n")
    kept = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            kept.append("\n".join(lines[node.lineno - 1:node.end_lineno]))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return "\n".join(kept) + "\n\n\n" + "\n".join(lines[function.lineno - 1:function.end_lineno]) + "\n"


def analyze_one(path, function):
    """Runs in its own process. The same call that Pythia's instrument.py makes."""
    warnings.simplefilter("ignore")
    from pythia.analysis import analyze_and_transform
    try:
        code = analyze_and_transform(filename=Path(path), function_name=function,
                                     print_invariants=False, simplify=False)
    except Exception as error:
        frames = traceback.extract_tb(error.__traceback__)
        inside = [f for f in frames if "/pythia/" in f.filename.replace("\\", "/")]
        return {"accepted": False, "error": type(error).__name__,
                "message": re.sub(r"( object)? at 0x[0-9a-f]+", "", str(error)),
                "raised_in": f"{Path(inside[-1].filename).name}:{inside[-1].lineno} {inside[-1].name}",
                "notes": getattr(error, "__notes__", [])[:2]}
    commits = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Attribute) and n.func.attr == "commit"]
    assert len(commits) == 1, "accepted, but the marked loop was not instrumented"
    return {"accepted": True, "saves": [a.id for a in commits[0].args], "code": code}


def analyze(pythia, source, function, keep_code=False):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "program.py"
        path.write_text(source, encoding="utf-8", newline="\n")
        done = subprocess.run([sys.executable, __file__, "--one", str(pythia), str(path), function],
                              capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    if not keep_code:
        result.pop("code", None)
    return result


def known_numpy(pythia):
    tree = ast.parse((pythia / "typeshed_mini/numpy.pyi").read_text(encoding="utf-8"))
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ("random", "linalg"):
            names |= {f"{node.name}.{f.name}" for f in node.body if isinstance(f, ast.FunctionDef)}
    return names


def reading(source, name, known):
    """What the function contains, read from its source. Pythia is not involved."""
    function = next(n for n in ast.parse(source).body
                    if isinstance(n, ast.FunctionDef) and n.name == name)
    nodes = list(ast.walk(function))
    arguments = function.args.posonlyargs + function.args.args + function.args.kwonlyargs
    calls = {ast.unparse(n.func) for n in nodes if isinstance(n, ast.Call)}
    calls = {c for c in calls if re.fullmatch(r"[\w.]+", c)}
    builtins = {"range", "print", "len", "int", "float", "max", "min", "abs", "list", "dict", "next"}
    stored = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    stored |= {a.arg for a in arguments}
    return {
        "parameters": len(arguments),
        "annotated_parameters": sum(a.annotation is not None for a in arguments),
        "keyword_only_without_default": sum(d is None for d in function.args.kw_defaults),
        "uses": sorted(
            ({"try"} if any(isinstance(n, ast.Try) for n in nodes) else set())
            | ({"with"} if any(isinstance(n, ast.With) for n in nodes) else set())
            | ({"generator expression"} if any(isinstance(n, ast.GeneratorExp) for n in nodes) else set())
            | ({"f-string"} if any(isinstance(n, ast.JoinedStr) for n in nodes) else set())
            | {f"{c}()" for c in ("locals", "hasattr") if c in calls}
            | ({"*args or **kwargs in a call"} if any(
                isinstance(n, ast.Call) and (any(isinstance(a, ast.Starred) for a in n.args)
                                             or any(k.arg is None for k in n.keywords)) for n in nodes) else set())),
        "numpy_calls_without_note": sorted(c for c in calls if c.startswith("np.") and c[3:] not in known),
        "other_calls_without_note": sorted(c for c in calls if not c.startswith("np.")
                                           and c not in builtins and c.split(".")[0] not in stored),
    }


def check_inputs(pythia, sdist):
    files = [pythia / "instrument.py", *sorted((pythia / "pythia").glob("*.py")),
             *sorted((pythia / "typeshed_mini").iterdir())]
    blobs = sorted(hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest() for d in (f.read_bytes() for f in files))
    found = hashlib.md5(("\n".join(blobs) + "\n").encode()).hexdigest()
    assert found == PYTHIA_BLOBS, "Pythia files differ from revision 7105170"
    assert hashlib.sha256(sdist.read_bytes()).hexdigest() == SDIST_SHA256, "wrong scikit-learn archive"


def main():
    if sys.argv[1:2] == ["--one"]:
        sys.path.insert(0, sys.argv[2])
        print(json.dumps(analyze_one(*sys.argv[3:])))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("pythia", type=Path)
    parser.add_argument("sdist", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results/as-written.json")
    args = parser.parse_args()
    pythia = args.pythia.resolve()
    check_inputs(pythia, args.sdist)

    pool = ThreadPoolExecutor(os.cpu_count())

    def control(pair):
        program, stored = pair
        result = analyze(pythia, (REPO / program).read_text(encoding="utf-8"), "run", keep_code=True)
        same = result.pop("code", None) == (REPO / stored).read_text(encoding="utf-8")
        assert same, f"{program}: generated file differs from the stored one"
        return {"program": program, **result, "same_as_stored_file": same}

    controls = list(pool.map(control, CONTROLS))
    probes = list(pool.map(lambda item: {"change": item[0], **analyze(pythia, probe_source(item[1]), "run")},
                           PROBES.items()))
    assert probes[0]["accepted"]

    known = known_numpy(pythia)
    with tempfile.TemporaryDirectory() as temp:
        with tarfile.open(args.sdist) as archive:
            archive.extractall(temp, filter="data")
        package = Path(temp) / "scikit_learn-1.5.0/sklearn"
        assert list(find_loops(package)) == FROZEN, "the rule no longer finds the frozen list"

        def loop(item):
            number, (name, line, function) = item
            source = with_marker((package / name).read_text(encoding="utf-8"), line)
            return {"number": number, "file": name, "line": line, "function": function,
                    "whole_file": analyze(pythia, source, function),
                    "function_only": analyze(pythia, only_function(source, function), function),
                    "reading": reading(source, function, known)}

        loops = list(pool.map(loop, enumerate(FROZEN, 1)))

    report = {"pythia": "7105170f6c35fb14ce2ec9806160c1ecb4b1c102", "scikit_learn": "1.5.0",
              "python": platform.python_version(), "controls": controls, "loops": loops, "probes": probes}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    accepted = sum(l["whole_file"]["accepted"] for l in loops)
    print(f"{accepted} of {len(loops)} loops accepted as written; "
          f"{sum(l['function_only']['accepted'] for l in loops)} with the function alone; "
          f"{len(controls)} of {len(controls)} controls reproduced")


if __name__ == "__main__":
    main()
