#!/usr/bin/env bash
# Run one repo script in the pinned image, offline, with the repo read-only and a fresh
# writable /out.   Usage: tools/in_image.sh <host out dir> <baseline|fixed> <script> [args]
# "fixed" puts a patched copy of Pythia (pythia-fixes/apply_fixes.py) before the pinned one.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd -W)"
out="$1"; which="$2"; shift 2
mkdir -p "$out"
outw="$(cd "$out" && pwd -W)"
path=/opt/pythia:/repo/model-lab:/repo/linear-regression-lab
prep=true
if [ "$which" = fixed ]; then
  prep="python /repo/pythia-fixes/apply_fixes.py /opt/pythia /tmp/pythia-fixed >&2"
  path=/tmp/pythia-fixed:$path
fi
MSYS_NO_PATHCONV=1 docker run --rm --network none --read-only --tmpfs /tmp:rw,exec \
  --mount type=volume,destination=/work --mount "type=bind,source=$here,target=/repo,readonly" \
  --mount "type=bind,source=$outw,target=/out" -e TMPDIR=/work -e STEP=1 -w /work \
  -e BENCH_MODELS="${BENCH_MODELS:-}" -e IMAGE_ID="${IMAGE_ID:-}" -e SOURCE_COMMIT="${SOURCE_COMMIT:-}" \
  -e PYTHONPATH="$path" pythia-regression-lab:7105170-v2 \
  sh -c "$prep && exec python \"\$@\"" python "$@"
