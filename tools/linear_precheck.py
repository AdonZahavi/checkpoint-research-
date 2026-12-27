"""Before the full run: what Pythia selects for logistic and poly, and their numerical checks on 12 cases."""
from pathlib import Path
from instrument import generate_instrumented_file_text
import logistic, poly
from cases import make_case, quality
from boundary_checks import check_helpers
for name, module in (("logistic", logistic), ("poly", poly)):
    for mode in ("analyze", "naive"):
        code = generate_instrumented_file_text(mode, Path("/repo/model-lab/" + name + ".py"), "run")
        i = code.index("transaction.commit(")
        print(name, mode, "saves:", " ".join(code[i + 19:code.index(")", i)].split()))
    for dataset in ("256", "2048", "8192", "real"):
        for seed in (11, 29, 47):
            args, xt, yt = make_case(name, dataset, seed, 35)
            m = quality(name, module.run, args, xt, yt, seed)
            print(name, dataset, seed, {k: float(f"{v:.4g}") for k, v in m.items()})
print("helpers", check_helpers()["passed"])
