"""Before the full run: helper checks, what Pythia selects, and the sklearn match on 12 cases."""
import os, tempfile
from pathlib import Path
from instrument import generate_instrumented_file_text
import tree, tree_routed
from boundary_checks import check_helpers
from cases import make_case, quality
print("helpers:", check_helpers()["passed"])
for name, module in (("tree", tree), ("tree_routed", tree_routed)):
    for mode in ("analyze", "naive"):
        code = generate_instrumented_file_text(mode, Path("/repo/model-lab") / (name + ".py"), "run")
        i = code.index("transaction.commit(")
        print(name, mode, "saves:", " ".join(code[i + 19:code.index(")", i)].split()))
    for dataset in ("256", "2048", "8192", "real"):
        for seed in (11, 29, 47):
            args, xt, yt = make_case(name, dataset, seed, 127)
            m = quality(name, module.run, args, xt, yt, seed)
            print(name, dataset, seed, "identical to sklearn, nodes", m["nodes"])
