"""Smoke test for the pinned image: versions, Pythia's generated code, and known sizes.
Run inside the image with the repo mounted read-only at /repo."""
import os
import platform
import statistics as st
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from instrument import generate_instrumented_file_text

REPO = Path("/repo")
print("python", platform.python_version(), {p: version(p) for p in ("numpy", "scipy", "scikit-learn")})

# 1. Pythia regenerates exactly the files Or committed for forest, GMM and MLP.
for model in ("forest", "gmm", "mlp"):
    for mode in ("analyze", "naive"):
        code = generate_instrumented_file_text(mode, REPO / "model-lab" / f"{model}.py", "run")
        committed = (REPO / "model-lab/output/generated" / model / f"{mode}.py").read_text()
        print(model, mode, "same as Or's" if code == committed else "DIFFERENT")

# 2. Pythia's own K-Means example with 3,000 samples: bytes per save (compare with model-lab/STYLE-AUDIT.md).
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    source = Path("/opt/pythia/experiment/k_means/main.py")
    for mode in ("analyze", "naive"):
        path = Path(tmp) / f"{mode}.py"
        path.write_text(generate_instrumented_file_text(mode, source, "run"))
        subprocess.run([sys.executable, str(path), "3000", "5"], check=True, capture_output=True, timeout=120)
        sizes = [int(line.split()[1]) for line in (Path("results") / Path(tmp).name / f"{mode}.tsv").read_text().splitlines()]
        print("k_means 3000", mode, "saves", len(sizes), "mean bytes[1:-2] =", round(st.mean(sizes[1:-2]), 3))
