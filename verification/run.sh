#!/bin/bash
# Run one test of the verification guide on all versions of Pythia 1.5.
#
#     bash verification/run.sh TEST        TEST is a number from 1 to 10, see below
#
# It expects this layout, with this repository in `repo` and the virtual environment active:
#     original/   https://github.com/elazarg/pythia at revision 7105170, unchanged
#     running/    this repository at commit bb9e2a2: Pythia 1.5 with the running check
#     repo/       this repository: Pythia 1.5 strict and static, and all test scripts
#     out/        results and the full output of every test
set -u
cd "$(dirname "$0")/.."
BASE=$(cd .. && pwd)
export ORIGINAL_PYTHIA=$BASE/original RUNNING=$BASE/running/pythia-1.5
OUT=$BASE/out
mkdir -p "$OUT"

if [ "$(git -C "$ORIGINAL_PYTHIA" rev-parse --short=7 HEAD)" != 7105170 ] || [ -n "$(git -C "$ORIGINAL_PYTHIA" status --porcelain -uno)" ]; then
    echo "The folder $ORIGINAL_PYTHIA is not the unchanged revision 7105170"; exit 1
fi
if [ "$(git -C "$BASE/running" rev-parse --short=7 HEAD)" != bb9e2a2 ] || [ -n "$(git -C "$BASE/running" status --porcelain -uno)" ]; then
    echo "The folder $BASE/running is not the unchanged commit bb9e2a2"; exit 1
fi

failed=0
run() {                 # run NAME COMMAND...: keep the full output in out/NAME.txt
    local name=$1; shift
    echo "running $name ..."
    if ! "$@" > "$OUT/$name.txt" 2>&1; then
        failed=1
        echo "$name ended with an error or a failed check. The last lines of out/$name.txt:"; tail -5 "$OUT/$name.txt"
    fi
}
old() { env PYTHIA15="$RUNNING" "$@"; }      # the same test script, on the version with the running check
summary() { python verification/summary.py "$@"; }

started=$SECONDS
case "${1:-}" in
1)  own="linear-regression-lab/gradient.py linear-regression-lab/momentum.py model-lab/forest.py model-lab/gmm.py model-lab/mlp.py"
    run 1-names python pythia-1.5/tests/same_as_pythia.py "$ORIGINAL_PYTHIA" sklearn-rebuilt/loops/*.py $own
    run 1-names-running old python pythia-1.5/tests/same_as_pythia.py "$ORIGINAL_PYTHIA" sklearn-rebuilt/loops/*.py $own
    for name in 1-names 1-names-running; do
        echo "$name: $(grep -c ': SAME' "$OUT/$name.txt") the same, $(grep -c ': DIFFERENT' "$OUT/$name.txt") different"
    done ;;
2)  run 2-paper python pythia-1.5/tests/paper_programs.py "$ORIGINAL_PYTHIA" --out "$OUT/2-paper.json"
    run 2-paper-running old python pythia-1.5/tests/paper_programs.py "$ORIGINAL_PYTHIA" --out "$OUT/2-paper-running.json"
    summary "$OUT/2-paper.json" "$OUT/2-paper-running.json" ;;
3)  run 3-own python verification/loop_test.py verification/own_programs.py \
        --versions original,strict,static,running,locals --out "$OUT/3-own.json"
    summary "$OUT/3-own.json" ;;
4)  run 4-rebuilt python sklearn-rebuilt/rebuilt_test.py "$ORIGINAL_PYTHIA" --out "$OUT/4-rebuilt.json"
    run 4-rebuilt-running old python sklearn-rebuilt/rebuilt_test.py "$ORIGINAL_PYTHIA" --out "$OUT/4-rebuilt-running.json"
    summary "$OUT/4-rebuilt.json" "$OUT/4-rebuilt-running.json" ;;
5)  run 5-cost python sklearn-rebuilt/cost_test.py "$ORIGINAL_PYTHIA" --also running="$RUNNING" --out "$OUT/5-cost.json"
    run 5-cost-large python sklearn-rebuilt/cost_test.py "$ORIGINAL_PYTHIA" --also running="$RUNNING" --scale 20 --out "$OUT/5-cost-large.json"
    summary "$OUT/5-cost.json" "$OUT/5-cost-large.json" ;;
6)  run 6-small python pythia-1.5/tests/test_pythia15.py
    run 6-functions python pythia-1.5/tests/test_given_functions.py
    run 6-small-running python "$RUNNING/tests/test_pythia15.py"
    for name in 6-small 6-functions 6-small-running; do
        echo "$name: $(grep -c '^ok' "$OUT/$name.txt") ok, $(grep -c '^FAILED' "$OUT/$name.txt") failed"
    done ;;
7)  run 7-sklearn python outside-loops/crash_test.py --modes strict,pythia15,locals --out "$OUT/7-sklearn.json"
    run 7-sklearn-running old python outside-loops/crash_test.py --modes pythia15,locals --out "$OUT/7-sklearn-running.json"
    summary "$OUT/7-sklearn.json" "$OUT/7-sklearn-running.json" ;;
8)  run 8-libraries python outside-loops/crash_test.py --unseen --modes strict,pythia15,locals --out "$OUT/8-libraries.json"
    run 8-libraries-running old python outside-loops/crash_test.py --unseen --modes pythia15,locals --out "$OUT/8-libraries-running.json"
    summary "$OUT/8-libraries.json" "$OUT/8-libraries-running.json" ;;
9)  python verification/loop_test.py verification/new_loops.py --out "$OUT/9-new.json" | tee "$OUT/9-new.txt"
    failed=${PIPESTATUS[0]}
    summary "$OUT/9-new.json" ;;
10) mkdir -p "$OUT/checkpoints"              # a real disk, unlike /tmp on some systems
    ROWS=20000 python verification/loop_test.py verification/own_programs.py --folder "$OUT/checkpoints" \
        --versions original,strict,static,running,locals --out "$OUT/10-large.json" | tee "$OUT/10-large.txt"
    failed=${PIPESTATUS[0]}
    summary "$OUT/10-large.json" ;;
*)  sed -n 2,4p "$0"; exit 1 ;;
esac
echo "took $((SECONDS - started)) seconds"
exit "$failed"
