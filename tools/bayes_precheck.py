"""Before the full run: what Pythia selects for bayes, and the sklearn match on 12 cases."""
from pathlib import Path
from instrument import generate_instrumented_file_text
import bayes
from cases import make_case, quality
for mode in ("analyze", "naive"):
    code = generate_instrumented_file_text(mode, Path("/repo/model-lab/bayes.py"), "run")
    i = code.index("transaction.commit(")
    print("bayes", mode, "saves:", " ".join(code[i + 19:code.index(")", i)].split()))
for dataset in ("256", "2048", "8192", "real"):
    for seed in (11, 29, 47):
        args, xt, yt = make_case("bayes", dataset, seed, 32)
        m = quality("bayes", bayes.run, args, xt, yt, seed)
        print(dataset, seed, "identical to sklearn", {k: round(v, 4) for k, v in m.items()})
