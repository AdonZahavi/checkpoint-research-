# Fixed Pythia: three crash cases, and what the fixes cost

`../pythia-fixed` is a changed copy of Pythia (https://github.com/elazarg/pythia, revision 7105170, MIT
license). The original is not changed. The fixes wait for the agreement of its authors. The first commit of
the copy is the exact original, so `git diff` against that commit shows only the fixes.

| | General code pattern | Fix |
|---|---|---|
| 1 | Crash after the last save, when code after the loop needs a value that the loop did not need to save | Do not save after the last update. A restart repeats that update. |
| 2 | The marked loop is the last statement of another loop | Ask what is needed at the start of the loop body, not at the smallest successor |
| 3 | The body ends in `if`/`else`, or has a `continue` | Collect the changes at every end of the body, not at one |

Fixes 2 and 3 save variables that the original does not save. A copy of such a variable can be wrong. In
`branch_param`, `b` is a second name for the input `x`, and after a restart a copy of `b` would no longer change
together with `x`. So these variables are saved as follows (`checkpoint/links.py`). A restart runs the code before
the loop again, so it has every object that existed when the loop started. Such an object is saved as a link: the
variable that leads to it, and for a slice also its position. If the loop may change the object, its content is
saved too, and a restart writes it back into the same object. The content of an input is not saved, because the
original never saves inputs and they can be very large. A variable that cannot be saved is left out, as in the
original. All other variables are saved as before.

`PYTHIA_FIXES=1,2,3` (the default) chooses the fixes. With `PYTHIA_FIXES=` the copy behaves like the original.

## Results

| Programs | Crashes tested | Wrong, original | Wrong, fixes 1 and 2 | Wrong, fixes 1, 2 and 3 |
|---|---|---|---|---|
| Small programs for cases 1, 2, 3 | 66 | 24 | 13 (all case 3) | 0 |
| Small programs with second names and missing values | 81 (original), 85 (fixes) | 4 | 4 | 0 |
| Programs of the paper (5) | 45 | 1 | 0 | 0 |
| Training programs (12) | 129 | 1 | 0 | 0 |
| Rebuilt scikit-learn loops (16, two settings each) | 270 | 14 | 0 | 0 |
| Random programs (755, seeds 4 and 5) | 2,887 (original), 2,896 (fixes) | 207 | 45 | 0 |
| Random programs that share lists, arrays and inputs (443, seeds 51 to 54) | 2,337 (original), 2,340 (fixes) | 1,048 | 1,115 | 1,075 |

No program that is right after every crash with the original is wrong with the fixes. The last row was made to
be difficult: most of its loops write into an input, and no version saves that (see Known limits). There, 137
programs that the original already gets wrong are wrong at one more moment. The reason is fix 1, see below. An
earlier version, that saved copies instead of links, turned 37 right programs of that row into wrong ones.

`sharing.py` tests 41 small programs with slices, items of lists and dicts, and inputs that change. Six are
refused by every version. Each of the others is stopped once and twice. With all fixes, three programs are
wrong. All three write into an input, and are wrong with the original too.

`random_sharing.py` makes random programs that swap the items of a list, keep the keys or values of a dict, or get
an input that is a part of a bigger array. Of 630 programs, 219 are right with the original after one stop and
after two. None of them is wrong with the fixes. An earlier version (commit 7a1e636) failed here: it followed the
links after it had changed a list, copied slices of arrays with gaps, and could not save the keys of a dict.

**Size and time.** In the 49 runs of the paper's programs, training programs and scikit-learn loops, the fixed
copy saves the same variables as the original. It never writes more bytes, because the save after the last update
is gone, and the time is the same within the noise. More is written only where the original missed a variable:

| Program | Bytes, original | Bytes, fixes 1, 2 and 3 | Time of one save, original | Time of one save, fixed |
|---|---|---|---|---|
| `early_stopping` (three runs) | 3,990, 3,705, 3,420 | 5,243, 5,030, 4,698 | 0.04 ms | 0.08 to 0.09 ms |
| `nested_momentum` | 5,094 | 6,600 | 0.04 ms | 0.09 ms |

A link to an input takes less than 50 bytes, and to a slice about 100, however large the input is. In a loop with links, the objects that exist
at its start are listed once. That takes less than 0.01 ms for arrays, and 0.15 s for a list of 100,000 lists.

## Does fix 1 cause new problems?

`risks.py` tries situations that the other programs do not contain. After a crash behind the last save, fix 1
gives what the original gives after a crash just before that save. So a result can only get worse where the
original is already wrong one moment earlier. This was seen in four situations:

* The loop writes outside its variables, for example adds a line to a file: the last line is written twice.
* The loop uses numpy's global random numbers: the original is wrong after every save except the last one,
  and with fix 1 also after the last one. A generator kept in a variable (`default_rng`) is right.
* The loop writes into an input, which Pythia never saves (`param_write`): the original is wrong after a crash
  before the last save, and with fix 1 also after a crash behind it.
* Fix 1 without fix 2, for a marked loop inside another loop. Use the two together.

In 373 random programs (seed 6) with fix 1 alone, and with all fixes, no crash gave a wrong result where the
original was right. The same holds when the marked loop goes over a dict.

## Known limits

* `param_write`: wrong in all versions. The loop writes into an input, and Pythia never saves the inputs.
* An input counts as an input only if the function never gives its name another value.
* `single_end_param`: wrong in all versions. The original itself saves a second name for an input as a copy.
  The fixes do not change how the original's own variables are saved.
* `view_write`: wrong in all versions. It is not among the three cases.
* A changed object is written back only if it is a NumPy array or a common container of Python (list, dict, set,
  bytearray, deque and the dicts of `collections`). An object of
  another type, that only fix 2 or 3 saves and that the loop changes, is saved as a copy.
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
    python risks.py ORIGINAL
    python sharing.py ORIGINAL
    python random_sharing.py ORIGINAL lists --programs 350 --seed 21
    python random_loops.py ../pythia-fixed --programs 400 --seed 4 --same-address
    python random_loops.py ../pythia-fixed --programs 200 --seed 51 --same-address --shared lists
