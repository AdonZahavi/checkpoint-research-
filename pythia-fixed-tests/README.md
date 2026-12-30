# Fixed Pythia: three crash cases, and what the fixes cost

`../pythia-fixed` is a changed copy of Pythia (https://github.com/elazarg/pythia, revision 7105170, MIT
license). The original is not changed. The fixes wait for the agreement of its authors. The first commit of
the copy is the exact original, so `git diff` against that commit shows only the fixes.

| | General code pattern | Fix |
|---|---|---|
| 1 | Crash after the last save, when code after the loop needs a value that the loop did not need to save | Do not save after the last update. A restart repeats that update. In a loop whose save is not complete, act like the original. |
| 2 | The marked loop is the last statement of another loop | Ask what is needed at the start of the loop body, not at the smallest successor |
| 3 | The body ends in `if`/`else`, or has a `continue` | Collect the changes at every end of the body, not at one |

Fixes 2 and 3 save variables that the original does not save. A copy of such a variable can be wrong. In
`branch_param`, `b` is a second name for the input `x`, and after a restart a copy of `b` would no longer change
together with `x`. So these variables are saved as follows (`checkpoint/links.py`). A restart runs the code before
the loop again, so it has every object that existed when the loop started. Such an object is saved as a link: the
variable that leads to it, and for a slice also its position. If the loop may change the object, its content is
saved too, and a restart writes it back into the same object. The content of an input is not saved, because the
original never saves inputs and they can be very large. If one of these
variables holds something that can neither be linked nor safely copied, such as a slice of a masked array, that save
contains only what the original saves. All other variables are saved as before.

`PYTHIA_FIXES=1,2,3` (the default) chooses the fixes. With `PYTHIA_FIXES=` the copy behaves like the original.

## Results

| Programs | Crashes tested | Wrong, original | Wrong, fix 1 alone | Wrong, fixes 1 and 2 | Wrong, fixes 1, 2 and 3 |
|---|---|---|---|---|---|
| Small programs for cases 1, 2, 3 | 74 | 27 | 24 (cases 2 and 3) | 13 (all case 3) | 0 |
| Small programs with second names and missing values | 109 (original), 113 (fixes) | 4 | 4 | 4 | 0 |
| Programs of the paper (5) | 45 | 1 | 0 | 0 | 0 |
| Training programs (12) | 129 | 1 | 0 | 0 | 0 |
| Rebuilt scikit-learn loops (16, two settings each) | 270 | 14 | 0 | 0 | 0 |
| Random programs (755, seeds 4 and 5) | 2,887 (original), 2,896 (fixes) | 207 | 50 | 46 | 0 |
| Random programs that share lists, arrays and inputs (443, seeds 51 to 54) | 2,337 (original), 2,340 (fixes) | 1,048 | 1,042 | 1,029 | 977 |

No program that is right after every crash with the original is wrong with the fixes. In the programs that run
with the original without a crash, no fix gives a wrong result after a crash where the original gives the right
one, except in two programs of `random_sharing.py` with all three fixes (seed 23, programs 8 and 93), which the
original gets wrong too. This was compared for each crash separately. The last row was made to
be difficult: most of its loops write into an input, and no version saves that (see Known limits). An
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
| `early_stopping` (three runs) | 3,990, 3,705, 3,420 | 5,089, 4,887, 4,566 | 0.04 ms | 0.09 to 0.10 ms |
| `nested_momentum` | 5,094 | 6,435 | 0.04 ms | 0.10 ms |

A link to an input takes less than 50 bytes, and to a slice about 100, however large the input is. In a loop with links, the objects that exist
at its start are listed once. That takes less than 0.01 ms for arrays. At most 1,000
objects inside containers are listed. If an input holds more, a new list or array cannot be told from a part of the
input, and the save contains only what the original saves.

**The extra bytes can be large.** `work_array` makes an array in the outer loop, and the marked inner loop fills it
again in every update. Fixes 2 and 3 save the whole array each time. The original does not, and is right here only
by luck. Two small changes show this:

| Program | Array saved by the original | Original | Array saved by the fixes | With the fixes |
|---|---|---|---|---|
| `work_array`: `buf[:] = i` in every update | no | right | yes | right |
| `work_array_not_nested`: the same without the outer loop | yes | right | yes | right |
| `work_array_needed`: `buf[i] = i + 1` in every update | no | wrong after 3 of 8 crashes | yes | right |

So the fixes save what the original's own rule asks for. An array of 500,000 numbers made one such run take 1.0 s
instead of 0.28 s. Fix 3 has the same effect for an array that is replaced in one branch. To avoid it, Pythia would need
a new analysis that proves that the old content is never read.

## Does fix 1 cause new problems?

Fix 1 repeats the last update from the save before it. This is right only if that save is complete. So the
analysis checks each loop, and keeps the last save, as in the original, in three situations:

* A variable is missing from the save (cases 2 and 3 without their fixes).
* The loop writes into an input, also through a slice, `x.T`, `reshape` or an inner list. The analysis records
  every write where it happens (`Writes` in `pythia/dom_typed_pointer.py`), because its result at the end of the loop
  forgets an object that no variable holds any more.
* A variable is a view of an object that the loop changes, such as `d.values()` or a slice. A restart separates them.

If fixes 2 and 3 have to leave out their variables while the program runs, that save is kept too. A loop of these
kinds behaves as in the original, so fix 1 alone does not repair case 1 there. This includes a case 1 loop that also
writes into an input. Two earlier versions were less exact. Commit f68894a repeated the update in every loop,
and e0def01 missed writes through slices and inner lists.

With fix 1 alone, each crash was compared with the original in 2,319 random programs (`random_loops.py` with
seeds 4, 5, 7, 51 to 54, 61 and 62, and `random_sharing.py` with seeds 21 to 26 and 41 to 45). It was never wrong
after a crash where the original is right, and it never wrote more bytes.

`risks.py` tries situations that the other programs do not contain. Two remain where fix 1 is worse than the
original at one moment, after a crash behind the last save:

* The loop adds a line to a file: the last line can be written twice. The original also does this, after a crash
  between the line and the save.
* The loop uses numpy's global random numbers: the original is wrong after every save except the last one,
  and with fix 1 also after the last one. A generator kept in a variable (`default_rng`) is right.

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
