# Targeted tests: early stopping, and NumPy's global random generator

**These are not benchmark results.** The two topics were chosen *after* a quick check had already
shown how they behave ([`quick-check/`](quick-check/)). They show that a problem exists in ordinary
code and which way of writing the code triggers it. Do not count them in any average saving or
success rate, and do not mix them with the scikit-learn loops of the outside-loops study, whose
list was fixed before Pythia saw any of them. No times were measured.

Full numbers: [`results/TABLES.md`](results/TABLES.md), generated from the result files.

## Result in short

Each program was killed after **every** save, the last one included, and restarted. The table
counts the crashes after which the restart returned a wrong result (three seeds together). The 39
crashes of one program come from only three training runs, so read them as examples and not as a
failure rate.

| Program | Pythia 7105170 | Locals | Patched Pythia (experimental) |
|---|---:|---:|---:|
| 1. Early stopping, stop check after the `if`/`else` | 0 of 39 | 0 of 39 | 0 of 39 |
| 2. Early stopping, stop check inside the `else` | **12 of 39** | 0 of 39 | 0 of 39 |
| 3. Early stopping, no `else` | 0 of 39 | 0 of 39 | 0 of 39 |
| 4. Version 2 with its two branches in the opposite order (our addition) | 0 of 39 | 0 of 39 | 0 of 39 |
| Mini-batches from NumPy's global random generator | **33 of 36** | **33 of 36** | **33 of 36** |
| Matched control: the same batches, drawn before the loop | 0 of 36 | 0 of 36 | 0 of 36 |
| Restart-safe design: batches rebuilt from the step number | 0 of 36 | 0 of 36 | 0 of 36 |

The wrong restarts finished normally: no error, and no warning in their output.

## Early stopping

Early stopping means: after each update, measure the loss on separate validation data, keep the
best model so far, and stop when there was no improvement for `patience` updates in a row. All four
programs are the same logistic regression with a real stop (`break`) and with `wait` set back to 0
after an improvement. Only the end of the loop differs:

```python
# version 1                      # version 2                      # version 3
if loss < best_loss:             if loss < best_loss:             wait = wait + 1
    best_loss = loss                 best_loss = loss             if loss < best_loss:
    best = weights                   best = weights                   best_loss = loss
    wait = 0                         wait = 0                         best = weights
else:                            else:                                wait = 0
    wait = wait + 1                  wait = wait + 1              if wait == patience:
if wait == patience:                 if wait == patience:             break
    break                                break
```

The four versions return the same model and stop at the same update when nothing crashes.

**What goes wrong in version 2.** The pinned Pythia saves `wait` and `weights` but not `best` and
`best_loss`. This is [item 3 of the list of problems](../docs/PROPOSED-PYTHIA-FIXES.md): when the
two branches do not meet again before the loop repeats, only one of them is searched for changes.
After a restart the best model so far is forgotten, so the next update counts as "the best" even if
it is worse.

**Why 12 of 39 and not more.** If a better model is found after the restart, it replaces the
forgotten one and the result is right again. In these runs the harmful crashes are those between the
last improvement and the stop: the last 4 saves (`patience` is 4) of each of the 3 seeds. This is not
a general rule. For example, many programs count an improvement only if it is large enough. With
`loss < best_loss - 0.01` in version 2 and one seed (13), 5 of 15 crashes were harmful: after the last
4 saves and also after save 6, long before the end. An outside review found this example and its seed,
so it is exploratory and not part of the table above. Locals and the patched copy are right there too.

**"Wrong" means different from the run without a crash.** It does not always mean a worse model.
After these 12 crashes training stopped later (16 to 21 updates in place of 13 to 15). With seeds 11
and 29 the returned model had a slightly *lower* validation loss, because it was trained longer;
with seed 47 it was higher.

**The order of the branches matters too.** Version 4 is version 2 with the "no improvement" branch
written first, and it passes. So "the stop check is inside a branch" is not enough to trigger the
problem in this program: the improvement also has to be in the branch that Pythia does not look at.

**How this relates to published code.** We read two public packages.
[early-stopping-pytorch](https://github.com/Bjarten/early-stopping-pytorch/blob/fbd87a6135820700e27cda3448d5d54dc6fd3b0c/early_stopping_pytorch/early_stopping.py#L38-L51)
decides to stop inside the "no improvement" branch, written second as in version 2, but only sets a
flag there; its [example loop](https://github.com/Bjarten/early-stopping-pytorch/blob/fbd87a6135820700e27cda3448d5d54dc6fd3b0c/README.md#L55-L59)
checks the flag and stops afterwards.
[PyTorch Ignite](https://github.com/pytorch/ignite/blob/643c3d91dd315d783ae9e3e8af0c905abb1837d4/ignite/handlers/early_stopping.py#L219-L231)
writes the "no improvement" branch first, as in version 4. Both keep their state in an object and not
in variables of the loop, and we did not run either of them through Pythia, so this says nothing about
how Pythia would handle them.

**What was predicted.** The answer to our proposal predicted that version 1 would be right and
version 2 wrong. That was after the quick check and before the runs of these programs. Both are
confirmed.

## NumPy's global random generator

`np.random.seed(seed)` is called once before the loop and every update draws its mini-batch with
`np.random.randint`. The position of that generator is kept inside NumPy, not in a variable of the
training function, so neither Pythia nor Locals saves it. A restart runs the lines before the loop
again, which seeds the generator again, and training continues with the *first* batches in place of
the next ones. Only a crash after the last save is harmless, because no update is left: that is the
other 3 of 36.

This is a limit of saving local variables, not a mistake in Pythia's analysis, and our patch does
not change it. The matched control trains on exactly the same batches and returns the same weights,
but draws all of them before the loop, so the generator's position does not matter: all restarts are
right. A second program shows a design that needs no table: it rebuilds a generator from the seed and
the step number for every batch. Its batches are different ones, so it is not a comparison with the
first program.

## How the crashes are made

- Three seeds (11, 29, 47); small made-up data; at most 60 updates and `patience` 4 for early
  stopping, 12 updates for the random generator.
- Every attempt is a separate process. It is killed with `SIGKILL` right after save number *k* has
  succeeded, then restarted, for every *k*. This is the crash of a program, not of the computer: the
  files that the process wrote are intact.
- A crash counts only if the process was killed, the snapshot holds save *k*, and the restart loaded
  it and then ran every following update, up to an observed stop or the last update. All 558 crashes
  per Pythia version (the exploratory program included) do.
- After a `break` the stopping update is not saved, so a restart after the last save repeats that
  one update. Without a crash, every generated program stops at the same update as the original.
- For speed the processes are forked from a few workers. As a check, 44 crashes per Pythia version are
  repeated with `tools/strict_last.py`, which starts a new Python each time. All of them ran the same
  updates and returned the same bytes.

`tests.py` fails if a crash does not meet these conditions, if a case is missing or present twice, if
the versions differ outside the end of the loop, or if the saves with a wrong result are not exactly
those in [`expected.json`](expected.json). For the main programs that list comes from our first run, so
it shows that later runs agree with it and not that we knew it before. Before the first run we only
wrote down which programs would be right or wrong (`PREDICTED` in `tests.py`); the files here cannot
prove that order. As a test of the checks, `run.sh` also alters copies of the two reports in 26 ways
(for example a restart that skips updates), and every altered copy must be rejected.

An outside review of the first version of these tests confirmed the numbers and showed that the
checks were too loose. The rules above, the matched control and the minimum-improvement example come
from that review. No number in the first table changed.

## Reproduce

Docker with the image of this repository, from Git Bash. One to two minutes each:

```
targeted-tests/run.sh          # the tests above
targeted-tests/run.sh quick    # the earlier quick check
```

The quick check also contains small gradient-boosting and t-SNE loops. Both passed every crash.
They were not developed further: they ran on 400 rows for 6 updates, which is too small to say
anything about savings in general.
