#!/usr/bin/env bash
# Run a Python file from the repo inside the pinned image, offline, repo read-only.
# Usage: ./inbox.sh model-lab/tree_probe.py [args]   (output dir: ./out-local)
here="$(cd "$(dirname "$0")" && pwd -W)"
mkdir -p "$(dirname "$0")/out-local"
MSYS_NO_PATHCONV=1 docker run --rm --network none --read-only --tmpfs /tmp:rw \
  --mount type=volume,destination=/work -e TMPDIR=/work -e STEP=1 \
  -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  --mount "type=bind,source=$here,target=/repo,readonly" \
  --mount "type=bind,source=$here/out-local,target=/out" \
  -w /work -e PYTHONPATH=/opt/pythia:/repo/model-lab:/repo/linear-regression-lab \
  pythia-regression-lab:7105170-v2 python "/repo/$1" "${@:2}"
