# Fixed Pythia: three crash cases, and what the fixes cost

`../pythia-fixed` is a changed copy of Pythia (https://github.com/elazarg/pythia, revision 7105170, MIT
license). The original is not changed. The fixes wait for the agreement of its authors. The first commit of
the copy is the exact original, so `git diff` against that commit shows only the fixes.

| | General code pattern | Fix |
|---|---|---|
| 1 | Crash after the last save, when code after the loop needs a value that the loop did not need to save | Do not save after the last update. A restart repeats that update. |
| 2 | The marked loop is the last statement of another loop | Ask what is needed at the start of the loop body, not at the smallest successor |
| 3 | The body ends in `if`/`else`, or has a `continue` | Collect the changes at every end of the body, not at one |

`PYTHIA_FIXES=1,2,3` (the default) chooses the fixes. With `PYTHIA_FIXES=` the copy behaves like the original.

## Results

| Programs | Crashes tested | Wrong, original | Wrong, fixed |
|---|---|---|---|
| Small programs for cases 1, 2, 3 | 66 | 24 | 0 |
| Programs of the paper (5) | 45 | 1 | 0 |
| Training programs (12) | 129 | 1 | 0 |
| Rebuilt scikit-learn loops (16, two settings each) | 270 | 14 | 0 |
| Random programs (755, seeds 4 and 5) | 2,887 and 2,896 | 207 | 0 |

In the 49 runs of the paper's programs, training programs and scikit-learn loops, the fixed copy saves the
same variables as the original. It writes the same bytes, or less, because the save after the last update is
gone. More is saved only where the original missed a variable: `early_stopping` writes 19% to 25% more in
total, `nested_momentum` 19% more in total and 43% more for each save. Time differences are within the noise.

## Known limits

* `branch_param`: the original is right and the fixed copy is wrong. A second name for an argument is set in a
  branch, and the argument is changed after the loop. Pythia never saves arguments.
* `view_write` and `param_write`: wrong in both. They are not among the three cases.
* `loop_ends_branch`: wrong in both. The original's bytecode reader loses a statement when an ordinary loop is
  the last statement of an `if` branch and the `else` leaves the marked loop.
* A marked loop inside another loop may start again from the first round after a crash, because the key that
  recognises a restart contains a memory address. The result is right, but work is repeated.
* Two marked loops inside each other were not tested.

## Run

Python 3.12 with numpy 1.26.4, scipy 1.17.1, scikit-learn 1.5.0, networkx and black. ORIGINAL is a checkout of
Pythia at revision 7105170. FOLDER is a checkout of pull request 2 of this repository, for the scikit-learn loops.

    python check.py crashes ORIGINAL --size 256 [--rebuilt FOLDER]
    python check.py times ORIGINAL [--rebuilt FOLDER]
    python random_loops.py ../pythia-fixed --programs 400 --seed 4 --same-address
