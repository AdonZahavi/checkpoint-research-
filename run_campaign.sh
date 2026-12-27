#!/usr/bin/env bash
# The whole follow-up campaign, in the pinned image, offline. Every run writes to a NEW folder
# results/campaign-<time>/ (it refuses to reuse an existing one) and records the image ID, the
# source commit, the command and a completion marker.
# Every step is a script that exits with an error unless exactly the cases listed in
# tools/expected_cases.json ran, each once, with the outcomes listed there (for example: with the
# pinned Pythia only ALS returns a wrong model in the strict last-save test). The campaign stops
# at the first such error. The last step, tools/make_tables.js --check, reads every result file
# again and recomputes every verdict; the completion marker is written only if that passes.
# Needs Docker (the pinned image), Git Bash and Node.js.
#   Usage: ./run_campaign.sh            (everything, 15 to 20 minutes on our laptop)
#          ./run_campaign.sh quick      (everything except the two ALS timing campaigns;
#                                        marked COMPLETE-QUICK, not usable for RESULTS.md)
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-full}"
case "$mode" in full|quick) ;; *) echo "usage: $0 [quick]" >&2; exit 2 ;; esac
image=pythia-regression-lab:7105170-v2
mkdir -p results
out="results/campaign-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"   # no -p: fails if the folder already exists
# Assign first and export afterwards: "export X=$(command)" would hide a failed command.
IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$image")"
commit="$(git rev-parse HEAD)"
dirty="$(git status --porcelain -- model-lab tools pythia-fixes run_campaign.sh)"
case "$IMAGE_ID" in sha256:*) ;; *) echo "no image id for $image" >&2; exit 1 ;; esac
case "$commit" in ????????????????????????????????????????) ;; *) echo "no commit id" >&2; exit 1 ;; esac
SOURCE_COMMIT="$commit${dirty:+ +uncommitted}"
export IMAGE_ID SOURCE_COMMIT
{ echo "image $image $IMAGE_ID"; echo "source $SOURCE_COMMIT"; echo "command $0 $*"; echo "mode $mode"; echo "start $(date -Is)"; } > "$out/RUN-INFO.txt"
step() { echo "== $1 $(date +%T)"; shift; "$@" 2> >(grep -v --line-buffered "CRIU is not available" >&2); }
img() { IMAGE_ID="$IMAGE_ID" SOURCE_COMMIT="$SOURCE_COMMIT" tools/in_image.sh "$@"; }
for which in baseline fixed; do
  step "tests of the proposed Pythia fixes ($which)" img "$out/pythia-fix-tests" $which /repo/pythia-fixes/fix_tests.py /out/$which.json $which
  step "what each Pythia saves ($which)" img "$out/selections" $which /repo/tools/selections.py /out $which
  step "strict crash after the last save ($which)" img "$out/strict-last" $which /repo/tools/strict_last.py /out/$which.json $which
done
step "generated files, pinned against patched" img "$out/selections" baseline /repo/tools/compare_selections.py /out
step "fresh-storage promises" img "$out/checks" baseline /repo/tools/helper_contracts.py /out/helper-contracts.json
step "extra model checks" img "$out/checks" baseline /repo/tools/extra_reference_checks.py /out/extra-reference-checks.json
# Every checkpoint size in model-lab/output/*.json (all twelve programs, every size, seed and save)
# is measured again with the code of this commit and must be identical.
step "stored checkpoint sizes measured again" img "$out/checks" baseline /repo/tools/verify_bytes.py /out/verify-bytes.json /repo/model-lab/output
step "targeted kills (trees while growing, DQN overwrite/sync)" img "$out/targeted-kills" baseline /repo/tools/targeted_kills.py /out/baseline.json baseline
if [ "$mode" = full ]; then
  # ALS measured with Or's protocol (bench.py stops on the first failed comparison), once with
  # the pinned Pythia (selects only items) and once with the patched copy (users + items).
  for which in baseline fixed; do
    step "ALS with Or's protocol ($which)" env BENCH_MODELS=als IMAGE_ID="$IMAGE_ID" SOURCE_COMMIT="$SOURCE_COMMIT" \
      tools/in_image.sh "$out/als-$which" $which /repo/model-lab/bench.py
  done
fi
echo "end $(date -Is)" >> "$out/RUN-INFO.txt"
if [ "$mode" = full ]; then
  step "final validation of every result file" node tools/make_tables.js --check "$out"
  echo "COMPLETE" > "$out/COMPLETE"
  echo "every step ran and gave its expected outcome: $out"
else
  step "final validation of every result file" node tools/make_tables.js --check-quick "$out"
  echo "COMPLETE-QUICK: no ALS timing campaigns. tools/make_tables.js needs a full campaign." > "$out/COMPLETE-QUICK"
  echo "quick campaign: every step ran and gave its expected outcome (ALS timing not run): $out"
fi
