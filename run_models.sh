#!/usr/bin/env bash
# Full protocol for some models in the pinned image, offline: Or's bench.py, then the crash
# right after the last save.   Usage: ./run_models.sh hmm,lora
here="$(cd "$(dirname "$0")" && pwd -W)"
run() { MSYS_NO_PATHCONV=1 docker run --rm --network none --read-only --tmpfs /tmp:rw \
  --mount type=volume,destination=/work --mount "type=bind,source=$here,target=/repo,readonly" \
  --mount "type=bind,source=$here/model-lab/output,target=/out" -e TMPDIR=/work -e STEP=1 \
  -e BENCH_MODELS="$1" -w /work -e PYTHONPATH=/opt/pythia:/repo/model-lab:/repo/linear-regression-lab \
  pythia-regression-lab:7105170-v2 python "${@:2}"; }
echo "start $(date +%T)"
run "$1" /repo/model-lab/bench.py 2>&1 | grep --line-buffered -v CRIU
echo "bench done $(date +%T)"
run "" /repo/tools/crash_after_last.py ${1//,/ } 2>&1 | grep --line-buffered -v CRIU
echo "all done $(date +%T)"
