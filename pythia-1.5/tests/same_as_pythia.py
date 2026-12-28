"""Compare the names chosen by the original Pythia and by Pythia 1.5 on the same typed programs.

    python same_as_pythia.py PYTHIA_FOLDER PROGRAM.py [PROGRAM.py ...]

PYTHIA_FOLDER is an unchanged copy of the original (revision 7105170). It is imported, not modified.
Every program has one function with one loop marked `# type: int`. For each program this prints what
the original saves, what Pythia 1.5 saves at every update, and what it adds at the last update. The
original's code overlooks the added names: they are needed only if all updates are already done.
"""
import ast
import importlib.util
import os
from pathlib import Path
import sys
import warnings

sys.path.insert(0, os.environ.get("PYTHIA15", str(Path(__file__).resolve().parents[1])))
from pythia15.analysis import choose                                       # noqa: E402
from pythia15.transform import marked_line                                 # noqa: E402


def marked_function(source):
    for node in ast.parse(source, type_comments=True).body:
        if isinstance(node, ast.FunctionDef) and any(
                isinstance(n, ast.For) and n.type_comment for n in ast.walk(node)):
            return node.name
    raise ValueError("no marked loop")


def original_choice(path, function):
    from pythia.analysis import analyze_function
    try:
        found = analyze_function(path, function, simplify=False)[function].dirty_map
    except Exception as error:
        return f"rejected: {type(error).__name__} {str(error)[:80]}"
    return sorted(set().union(*found.values()))


def compare(path):
    source = path.read_text()
    function = marked_function(source)
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("program", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    line = marked_line(source, function)
    choice = choose(source, vars(module), function, line)
    return original_choice(path, function), [n for n in choice.save if n not in choice.last], choice.last


def main():
    folder, *programs = [Path(a).resolve() for a in sys.argv[1:]]
    warnings.simplefilter("ignore")
    sys.path.insert(0, str(folder))
    os.chdir(folder)                      # the original looks for its type notes here
    differ = 0
    for path in programs:
        original, always, last = compare(path)
        rejected = isinstance(original, str)
        differ += not rejected and original != always
        print(f"{path.parent.name}/{path.name}: "
              + ("not comparable" if rejected else "SAME" if original == always else "DIFFERENT"))
        print(f"    original             {original}\n    1.5, every update    {always}")
        if last:
            print(f"    1.5, last update     also {last}")
    print(f"{differ} programs with different names")
    return differ


if __name__ == "__main__":
    sys.exit(bool(main()))
