#!/usr/bin/env bash
# Run the targeted tests in the pinned image, with Pythia 7105170 and with the patched copy at the
# same time, and write results/. One to two minutes. Needs Docker and Git Bash.
#   targeted-tests/run.sh          the tests of tests.py
#   targeted-tests/run.sh quick    the earlier quick check (quick-check/)
set -euo pipefail
cd "$(dirname "$0")/.."
image=pythia-regression-lab:7105170-v2
out=targeted-tests/results
script=/repo/targeted-tests/tests.py
if [ "${1:-}" = quick ]; then out=targeted-tests/quick-check/results; script=/repo/targeted-tests/quick-check/quick_check.py; fi
IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$image")"
commit="$(git rev-parse HEAD)"
dirty="$(git status --porcelain -- targeted-tests/*.py targeted-tests/*.json targeted-tests/programs tools pythia-fixes)"
SOURCE_COMMIT="$commit${dirty:+ +uncommitted}"
export IMAGE_ID SOURCE_COMMIT
mkdir -p "$out"
pids=()
for which in baseline fixed; do
  if [ "${1:-}" = quick ]; then args=(); else args=("/out/$which.json" "$which"); fi
  tools/in_image.sh "$out" "$which" "$script" "${args[@]}" > "$out/$which.txt" 2> "$out/$which.err" & pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
for which in baseline fixed; do echo "== $which"; cat "$out/$which.txt"; done
if [ "$failed" = 1 ]; then cat "$out"/*.err >&2; exit 1; fi
rm -f "${out:?}"/*.err
if [ "${1:-}" != quick ]; then
  tools/in_image.sh "$out" baseline "$script" table /out /out/TABLES.md 2> /dev/null
  tools/in_image.sh "$out" baseline "$script" tamper /out 2> /dev/null
  echo "wrote $out/TABLES.md"
fi
