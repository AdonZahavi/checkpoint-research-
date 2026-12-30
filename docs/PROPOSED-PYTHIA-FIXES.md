# Problems found in Pythia (revision 7105170), with proposals

These come from our model tests and from three outside reviews of them (December 2026). Each item
says what goes wrong, the smallest example, what we propose, and how we checked it. **Nothing
here changes the pinned Pythia**: the patch is applied to a *copy* by
[`pythia-fixes/apply_fixes.py`](../pythia-fixes/apply_fixes.py), and every measurement in
[RESULTS.md](../RESULTS.md) says which Pythia produced it.

**How far to trust the patch: it is experimental.** The problems below are real and each has a
small program that shows it. The patch for items 1 and 3 is a different matter. It touches the
rule that decides what is saved, which is the heart of Pythia, and every review round found a new
program that it breaks. Today **three small programs are right with the pinned Pythia and wrong
with the patch** (`rebind_view.py`, `param_alias.py`, `unbound_if.py`; items 4, 5 and 6). We
expect there are more. Our suggestion:

- **Fix 2** is one independent line. Adopt it.
- **Items 1 and 3**: report the bugs with their test programs. Treat our patch as one possible
  direction and as a set of tests for the authors. Do not merge it as it is.

| # | Problem | Severity | Status |
|---|---|---|---|
| 1 | A crash after the **last** save restores an exhausted loop, and values needed *after* the loop are missing | High: silent wrong result | Experimental fix, with tests |
| 2 | Locals (naive mode) can erase the first statement of a function that has no docstring | High for the baseline, did not affect our numbers | One-line fix, with tests |
| 3 | A loop body that ends in an `if`/`else`: a change made in only one branch can be missed | High: silent wrong result | Experimental fix, with tests |
| 4 | NumPy views: a write through a slice is not seen as a change of the base array, and a restored view loses its link to its base, in Pythia mode and in Locals | High where it applies | **Not fixed.** Three failing tests; one is worse with our patch |
| 5 | Arguments: a change made in place to an argument is not saved, in Pythia mode and in Locals; a second name for an argument is restored as a separate object | High where it applies: silent wrong result | **Not fixed.** Two failing tests; one is worse with our patch |
| 6 | A name can be saved before it has a value: the instrumented program stops with `UnboundLocalError` in a normal run | High: a correct program stops | **Not fixed.** Two failing tests; one fails only with our patch |
| 7 | `STEP=k` saves at steps where `i % k` is 0 **or 1**, so `STEP=2` still saves every step | Low: runtime option | Proposed only |
| 8 | The snapshot key hashes `repr(locals())`, which shortens large arrays, and keeps 6 hex digits | Medium: a different input can pick up an old snapshot | Proposed only |
| 9 | Missing operations in the bundled type notes (`int.__sub__`, `int.__mod__`, optional arguments) | Low: forces odd code (`top + -1`) | Proposed only |
| 10 | One example in Pythia's own `experiment/` folder (`omp_claud`) fails to analyse | Low | Reported only |
| 11 | A helper marked `@new` is trusted without a check | Medium: a wrong promise makes the analysis unsound | Proposed: an optional runtime check |
| 12 | Loop shapes that are unsupported or that we did not test (nested marked loops, `break`, `continue`, exceptions) | Unknown | Reported only |
| 13 | Programs that change a small part of one large object get almost no saving (forest 0.01%, stored-rows tree 0.07%, DQN 1.7%) | Not a bug: an opportunity | Ideas only, not tested |

**How the small programs are tested.** `pythia-fixes/fix_tests.py` runs every program in
`pythia-fixes/tests/` once with the pinned Pythia and once with the patched copy, in Pythia mode
and in Locals mode. First the instrumented program runs with no interruption and must give the
original program's result. Then it is killed right after its first save and right after its last
save (the K-Means case has one update, so one kill), restarted, and compared with the original
program's result. The three Locals-initialisation programs of item 2 are only run without
interruption. The expected outcome of every case is written down in
`tools/expected_cases.json`, and all outcomes are in RESULTS.md section 8.

## 1. Values needed after the loop are not saved

**What happens.** Pythia saves a name if it is *live* (some later code may read its current value)
at the loop body's entry, and it was changed. After the last update, though, the saved iterator is
exhausted, so a restart from the last snapshot skips the loop and goes straight to the code after
it. A value that is rebuilt in every update and read only after the loop is not live at the body's
entry (the next update overwrites it before reading it), so it is never saved.

The code: `pythia/analysis.py`, function `run`: `pre_start_liveness_invariant = liveness_invariants.pre[loop_entry]`,
where `loop_entry` is the successor of the loop head with the smallest label
(`graph_utils.find_loop_entry`). The loop head has two successors, the body and the exit, and only
one of them is used.

**Smallest example** ([`pythia-fixes/tests/exit_value.py`](../pythia-fixes/tests/exit_value.py)):

```python
total = np.zeros(3)
last = np.zeros(3)
for step in range(steps):  # type: int
    last = x * 2.0
    total = total + last
return total, last
```

Pythia saves only `total`. Kill the process right after the last save and restart: the loop does
not run again, and `last` is returned as zeros.

**Where it shows up.** Our ALS program (`users` is rebuilt from `items` in every sweep and
returned) and Pythia's own K-Means example (`clusters`). In both, the restart *succeeds* and the
result is wrong: no error is raised. The other eleven programs pass the same test.

**Experimental fix, in two parts** (applied by `pythia-fixes/apply_fixes.py`).

*1a. Use what is live at every successor of the loop head*, the body entry and the loop exit:

```python
live = None
for successor in sorted(cfg.successors(loop_start)):
    here = liveness_invariants.pre[successor]
    live = here if live is None else LivenessVarLattice().join(live, here)
```

*1b. Save names that share an object together.* Restoring a saved name gives it a **new** object.
If another live name pointed to the same object and is not saved, a restart separates the two.
Example ([`shared_array.py`](../pythia-fixes/tests/shared_array.py)):

```python
a = np.zeros(3)
b = a
for i in range(n):  # type: int
    b = a
a[0] = 7
return b          # [7, 0, 0]
```

With 1a alone, `b` is saved (it is read after the loop) and `a` is not (it never changes in the
loop). After a restart from the last save, `a` is rebuilt, `b` is loaded as a separate array, and
`a[0] = 7` no longer reaches `b`: the result is `[0, 0, 0]`. The pinned Pythia gets this program
right (it saves nothing, and the code before the loop rebuilds both names), so **1a alone would
have been a regression**. The second review found this. Part 1b adds to the saved names every live
name that may point to an object that a saved name can reach, repeated until nothing is added;
they then go into one pickle, which keeps their sharing. With 1a and 1b, `a` and `b` are both
saved and the program passes.

**Where the patch is wrong.** The patch only adds names to what is saved, and one more saved name
is not always harmless: a saved name comes back as a new object, and it is read at every save.

- *A view.* Part 1b keeps two names together when the analysis knows they share an object. It
  does not know that a NumPy slice shares memory with its base array, so a view that 1a adds is
  restored cut off from its base (`rebind_view.py`, item 4).
- *An argument.* The analysis does not treat an argument as an object with a place of creation,
  so 1b cannot see that a local name is a second name for an argument. The local name is saved
  alone and restored as a separate object (`param_alias.py`, item 5). The third review found this.
- *A name without a value yet.* A name that 1a or fix 3 adds is read by the save in every update,
  also in an update that comes before its first assignment (`unbound_if.py`, item 6). The third
  review found this.

The patch can also save more than strictly needed: a value that is read after the loop only on a
path that cannot happen after a save, or names that the analysis thinks *may* share an object but
never do.

Other options we considered:

- *Skip the last save* (so a crash at the end replays the last update). It keeps the small
  checkpoint but changes the recovery policy and costs one extra update on that crash.
- *Save the exit values only at the last save.* Needs a reliable way to know the iterator is
  exhausted without advancing it, which is not general.

**How we checked it.** With the patched copy:

- `exit_value.py` saves `last, total`; Pythia's K-Means example saves `centroids, clusters`;
  `shared_array.py` and `shared_list.py` save `a, b`. These four pass at every kill point.
- ALS saves `items, users` and passes the strict test; it is re-measured with Or's protocol in
  [RESULTS.md](../RESULTS.md). At 8,192 users its checkpoint grows from 1,469 to 263,650 bytes per
  save, which is still 95.2% smaller than Locals' 5,506,607.
- For the twelve programs and Pythia's six examples both versions generate 35 files, and
  **33 of them are byte-for-byte identical**. The two that differ are ALS and K-Means in Pythia
  mode (`tools/compare_selections.py`, `results/campaign-*/selections/`). Identical generated
  code saves the same names at the same places; it does not by itself promise identical timing.
  This comparison is of the whole patch (1a, 1b and 3 together). We did not run the parts
  separately, so it does not show which part changes which file.
- The small test programs are not part of those 35 files, and several of them do change
  (RESULTS.md section 8): four more restarts are right, and three programs are worse.

This is evidence on 12 programs, 6 examples and a dozen small tests. It is not a proof, and the
three programs above show that the patch is not safe to adopt.

## 2. Locals erases the first statement of a function without a docstring

**What happens.** Naive mode adds a line `[a, b, ...] = (None,) * n` that sets every saved name to
`None`. `pythia/ast_transform.py`, `Compiler.visit_FunctionDef`, inserts it at index 1 with the
comment "skip docstring, should work most of the time". Without a docstring, index 1 is *after*
the first real statement, so that statement's result is overwritten with `None`.

**Smallest example** ([`pythia-fixes/tests/no_docstring.py`](../pythia-fixes/tests/no_docstring.py)):
`total = x * 0.0` as the first line, then a loop that adds to `total`: the Locals version crashes
with `TypeError: unsupported operand type(s) for +: 'NoneType' and 'float'`. If the first value
is overwritten before use (`overwritten_first.py`), nothing goes wrong, so the bug only shows when
the first assignment is used.

**Did it affect our numbers?** No. Every training function we measured, and every Locals file in
Pythia's `experiment/` folder, has a docstring, so the line lands after it. We found the bug
when an early DQN draft without a docstring crashed; that draft was never measured.

**Proposed fix** (applied by `pythia-fixes/apply_fixes.py`):

```python
res.body.insert(1 if ast.get_docstring(res) is not None else 0, initialize)
```

**How we checked it.** These three programs are run without interruption. With the patched copy,
`no_docstring.py` runs and matches the original. `with_docstring.py` is generated exactly as
before. `overwritten_first.py` gives the same result, but its generated code changes: the
initialisation line now comes before the first statement instead of after it. The Locals files of
all twelve programs and of Pythia's examples are byte-identical to the pinned Pythia's.

## 3. A change made in only one branch at the end of the loop body can be missed

**What happens.** To decide what changed during an update, `analysis.run` looks at the state at
the end of the loop body: `typed_pointer_invariants.post[loop_end]`, where
`graph_utils.find_loop_end` returns the block with the **largest label** among the blocks that
lead to the loop head. When the body ends in an `if`/`else`, two blocks jump back to the loop
head, and the changes made in the other one are not seen.

**Smallest example** ([`branch_write.py`](../pythia-fixes/tests/branch_write.py)):

```python
last = 0
for i in range(n):  # type: int
    if i == 0:
        last = 7
    else:
        t = i + 1
return last       # 7
```

The pinned Pythia saves no name. A restart restores `last = 0` and returns 0, after the first
save as well as after the last one, so this bug does not need the exhausted-iterator case of
item 1. The second review found it.

**In ordinary code.** One way to write early stopping triggers it: with the stop check inside the
`else`, the pinned Pythia forgets the best model so far, and 12 of 39 crashes gave a different result
from the run without a crash. Three other ways of ending the same loop pass. See the
[targeted tests](../targeted-tests/README.md).

**Experimental fix**: join the states of every block that jumps back to the loop head (the
predecessors of the head that the head dominates, so the block before the loop is not included):

```python
back = sorted(p for p in cfg.predecessors(loop_start) if dominated_by(dominators, p, loop_start))
post_end_invariant = typed_pointer_invariants.post[back[0]]
for p in back[1:]:
    post_end_invariant = typed_pointer_analysis.join(post_end_invariant, typed_pointer_invariants.post[p])
```

The third review read this part and agrees that it is the right test for structured loops. It
also points out its limit: the join says that a name *may* have changed, not that it has a value
at every save (item 6).

**How we checked it.** With the patched copy `branch_write.py` saves `last` and passes at both
kill points. Among the 35 generated files of the twelve programs and the six examples, the whole
patch changes only ALS and K-Means. We did not run this part without the others, so we cannot say
from a measurement that it changes none of them on its own.

A `continue` statement also creates a second jump back to the loop head, and it skips that
update's save. **We did not test `continue`** (our test expects one save per update). The third
review tried one such program on its own setup: with the pinned Pythia the restart after the last
save was wrong, with the patch it was right.

## 4. NumPy views (not fixed)

`b = a[:]` makes `b` a *view*: a second array object that uses the memory of `a`. Two things go
wrong with views, and neither is fixed here.

1. **The analysis does not connect a slice to its base array.** A write through `b` is not seen
   as a change of `a`.
2. **Pickle does not keep the link.** A view is written as an array of its own, so after a restart
   a write through one name no longer reaches the other, even when both were saved.

Three small programs show it. "Pinned" and "patched" are Pythia mode; all outcomes are in
RESULTS.md section 8.

| Program | What it does | Pinned Pythia | Patched Pythia | Locals |
|---|---|---|---|---|
| [`view_write.py`](../pythia-fixes/tests/view_write.py) | `b = a[:]` before the loop; the loop writes `b[0] = i`; returns `a` | saves only `b`: wrong at both kill points | the same | wrong after the first save (`a` and `b` come back unrelated) |
| [`view_in_loop.py`](../pythia-fixes/tests/view_in_loop.py) | `b = a[:]` and `b[0] = i` inside the loop; returns `a` | saves nothing: wrong after the last save | the same | right |
| [`rebind_view.py`](../pythia-fixes/tests/rebind_view.py) | `b = a[:]` inside the loop; after the loop `a[0] = 7`; returns `b` | saves nothing: **right** | saves `b`: **wrong after the last save** | wrong after the last save |

The last row matters for the decision about our patch. The pinned Pythia saves nothing there, so a
restart runs the code before the loop again and rebuilds the view. Our patch saves `b` because it
is read after the loop (fix 1a), and the saved `b` comes back cut off from `a`. We found this with
our own extra probe after the second review.

**Possible directions**, for the authors: make the analysis treat a slice as sharing its base's
storage; then either save the base and rebuild the view from it on restart, or reject a program
that keeps a view alive across a save.

Among our twelve measured programs the patch changes only what ALS saves (item 1), so none of the
measured numbers depends on this item. We did not check whether a measured program keeps a view
alive across a save in a way that matters. Their crash tests pass, except ALS with the pinned
Pythia, which fails for the reason of item 1.

## 5. Arguments of the training function (not fixed)

Neither mode ever saves an argument. Locals leaves parameters out on purpose, and in the
analysis an argument is not an object with a place of creation, so the search for changed
objects passes over it. Two things follow.

**A change made in place to an argument is lost.**
[`param_write.py`](../pythia-fixes/tests/param_write.py):

```python
def run(x: np.ndarray, n: int) -> float:
    for i in range(n):  # type: int
        x[0] = x[0] + 1.0
    result = x[0]
    ...
```

After a restart the process has the caller's original `x` again, and the updates made before the
crash are gone. The result is wrong at both kill points, in Pythia mode and in Locals mode, with
the pinned and with the patched Pythia. A training function that updates a weight array that
the caller passed in is written exactly like this.

**A second name for an argument loses its link.**
[`param_alias.py`](../pythia-fixes/tests/param_alias.py): `b = x` before the loop and again inside
it; after the loop `x[0] = 7` and the result is read through `b`.

| | Saved names | After the first save | After the last save |
|---|---|---|---|
| Pinned Pythia, Pythia mode | none | right | **right** |
| Patched Pythia, Pythia mode | `b` | right | **wrong** |
| Locals, both versions | `b, i, result` | right | wrong |

The patch saves `b` because it is read after the loop (1a). Part 1b should then add `x`, but it
cannot see that `b` and `x` are one object. The third review found this and showed that saving
`b` and `x` together gives the right result.

**Did it affect our numbers?** No measured program changes its inputs:
`tools/helper_contracts.py` checks that every training run leaves its input arrays unchanged
(dataset 256, seed 11, two memory layouts). We did not check the measured programs for second
names of arguments; their crash tests pass, except ALS with the pinned Pythia (item 1).

**Possible directions**: treat arguments as objects in the search for changed and shared
objects; save an argument that the loop may change (the function then returns the right result,
but the caller's own object does not see the restored changes, which is a question about the
contract); or reject a loop that may change an argument, with a message.

## 6. A name can be saved before it has a value (not fixed)

The generated code reads every saved name at every save: `transaction.commit(a, ...)`. If a
saved name gets its first value only in a later update, the first save stops the program with
`UnboundLocalError`. No crash or restart is involved: a correct program stops in a normal run.

[`unbound_else.py`](../pythia-fixes/tests/unbound_else.py), with the **pinned** Pythia:

```python
for i in range(n):  # type: int
    if i == 0:
        t = i + 1
    else:
        a = 7
if n < 2:
    a = 0
return a          # 7 for n >= 2
```

Pythia saves `a` (it is needed after the loop and the last block of the body changes it), and
the save in update 0 reads it before any assignment. Locals mode is not affected: it sets every
saved name to `None` first.

[`unbound_if.py`](../pythia-fixes/tests/unbound_if.py) is a similar program with the assignment
in the first branch, reached in the second update. The pinned Pythia does not look at that branch
(item 3), saves nothing, and runs. **Our patch looks at both branches, saves `a`, and the program stops**: this is the second
case that the third review found.

We found `unbound_else.py` ourselves while checking the review's case in the pinned image.

**Possible directions**: check that a saved name has a value on every path that reaches the save;
or give saved names a first value the way Locals does (without resetting parameters); or reject
the loop with a message. None of our twelve programs is affected (their normal runs are compared
with the original program in every campaign).

## 7. `STEP=k` does not mean "every k steps"

`checkpoint/persist.py`, `Loader.commit`: `if self.i % STEP_VALUE in [0, 1]`. With `STEP=2` every
step is saved (`i % 2` is always 0 or 1); with `STEP=3` two of every three steps are saved. If
"save every k-th step" is meant, the test should be `self.i % STEP_VALUE == 0` (and the last
update should probably always be saved). All our runs use `STEP=1`, so this does not affect them.

## 8. The snapshot key can collide

`persist.Loader(__file__, locals())` names the snapshot folder by `compute_hash(module_filename, env)`:
an MD5 of the file and of `repr(locals())`, cut to 6 hex digits (24 bits). `repr` of a large
NumPy array shows only its corners (`[1, 2, 3, ..., 7, 8, 9]`), so two different inputs of the
same shape with the same corners get the same key, and the second run would *restore the first
run's snapshot*. Proposal: hash the arrays' bytes (or require an explicit run id) and keep the full
digest. Our harness avoids this by giving every run its own temporary folder.

## 9. Type notes that are missing

The bundled notes (`typeshed_mini`) give `int` addition, multiplication, floor division, true
division, power, `==`, `!=`, `<`, `>` and truth testing, and nothing else. We had to write
`top + -1` instead of `top - 1` and `step + (step // n) * (n * -1)` instead of `step % n`. Calls
that leave out optional arguments of some NumPy functions were also rejected. Adding `__sub__`,
`__mod__`, `__neg__`, `<=`, `>=` and the common optional arguments would let ordinary code through.
(Unsupported code is rejected with an error, so this is a convenience problem, not a correctness
one.)

## 10. One of Pythia's own examples does not analyse

`experiment/omp_claud/main.py` stops the analysis with `AssertionError: Expected Overloaded type,
got BOT` (both the pinned and the patched copy). The other five examples analyse.

## 11. `@new` promises are trusted

Pythia believes a helper marked `@new` returns fresh storage. One of ours did not always:
`np.ascontiguousarray(matrix.T)` returns a *view* when the input is column-major (we changed it to
`matrix.T.copy(order="C")`; it never happened on our inputs). A wrong promise makes the analysis
unsound without any warning. Proposal: an optional debug mode that checks, at run time, that the
result shares no memory with the arguments (`np.shares_memory`).
[`tools/helper_contracts.py`](../tools/helper_contracts.py) does this for our programs: on the
calls it observed, no call changed an argument, and no result shared memory with an argument of
that call or with the previous result of the same helper. That covers only the calls of those
runs and only those comparisons, not every possible input.

## 12. Loop shapes that are unsupported or untested

- **Two marked loops, one inside the other.** The generated code uses one name (`transaction`)
  for the loader, and the analysis resets its changed-state record at every marked loop. The
  second review reports that the inner loader overwrites the outer one. We did not test this;
  until it is designed for, a program with nested marked loops should be rejected.
- **`break`.** After a `break` the last save is from an earlier update, so a restart replays from
  there. The second and third reviews saw this work on their own setup (including a `break` in
  an unmarked inner loop); it is not part of our campaign. The later
  [targeted tests](../targeted-tests/README.md) crash loops that end with `break` after every save.
  One way of writing them gave wrong results, because of item 3. With the same `break` and the two
  missing names saved, those failures disappeared.
- **`continue`.** See item 3.
- **Exceptions.** The third review's program with `try`/`except` was rejected by the analysis, so
  exception handling is outside everything said here.
- The loop-head successor with the smallest label is not always the body: for a marked loop inside
  another loop it can be the exit. Part 1a uses every successor, so it does not depend on the order.

## 13. Where Pythia saves little today (ideas, not tested)

Items 1 to 12 are about wrong results and rough edges. This one is about checkpoint size. It is
a reading of the measurements in [RESULTS.md](../RESULTS.md), with ideas that we did **not** build
or test.

**What the numbers show** (largest synthetic size, bytes per save by rule A, Locals → Pythia):

| Program | Locals → Pythia | Saved | What is saved |
|---|---|---:|---|
| Random forest | 27,165 → 27,161 | 0.01% | The forest is one growing object; every update changes it |
| Decision tree, stored rows | 286,737 → 286,533 | 0.07% | Each waiting node keeps its rows; the whole table is saved again |
| Deep Q-network | 735,552 → 723,194 | 1.7% | One row of the replay memory changes per move; the whole memory is saved |

Pythia decides *which names* to save. Once a name is chosen, its whole object is written at every
save, even if one row changed. The other nine programs save 41.3% to 99.995% (ALS counted with
the patched Pythia, 95.2%): there Pythia leaves out most of the large locals that Locals saves.
The saved names of every program are in RESULTS.md section 5.

**Ideas.**

- *Save only the part that changed.* For an array or list that the loop changes in a few places
  (the replay memory, the node table), write the changed rows, or only what was appended, and
  rebuild from the last full save on restart. This needs a full starting snapshot and an ordered
  log of changes that survives a crash. We have no measurement of such a design. What we have is
  the hand-packed tree checkpoint of RESULTS.md section 7, one exact encoding we wrote by hand
  and not a proven minimum: by rule A it is 21.90 times smaller than Pythia's for the stored-rows
  tree and 3.00 times for the routed tree; while the tree is still growing the factors are 7.94
  and 4.15.
- *Tell the user why a name is saved.* The routed tree saves 41.3% where the stored-rows tree
  saves 0.07%, for the same algorithm written differently (Or's source-layout experiments ask the
  same question for his programs). A short report per loop, "saved `x` because line N changes it
  and line M reads it later", would let a user see what to restructure.
- *Do not save at every update when updates are cheap.* With a save after every update, the
  instrumented runs take from about 3 ms to a little over 20 ms longer per update than the
  uninstrumented ones (RESULTS.md section 3; this includes everything the instrumented run does
  differently, not only the write). A working `STEP` option (item 7) would cut the number of
  saves. A save in the background may help too, but only if it captures a consistent snapshot
  and finishes writing it. We measured neither.
