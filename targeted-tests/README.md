# Targeted tests: early stopping, and NumPy's global random generator

**These are not benchmark results.** The two topics were chosen *after* a quick check had already
shown how they behave ([`quick-check/`](quick-check/)). They show that a problem exists in ordinary
code and which way of writing the code triggers it. Do not count them in any average saving or
success rate, and do not mix them with the scikit-learn loops of the outside-loops study, whose
list was fixed before Pythia saw any of them. No times were measured.

Full numbers: [`results/TABLES.md`](results/TABLES.md), generated from the result files.

## Result in short

Each program was killed after **every** save, the last one included, and restarted. The table
counts the crashes after which the restart returned a wrong result (three seeds together).

| Program | Pythia 7105170 | Locals | Patched Pythia (experimental) |
|---|---:|---:|---:|
| 1. Early stopping, stop check after the `if`/`else` | 0 of 39 | 0 of 39 | 0 of 39 |
| 2. Early stopping, stop check inside the `else` | **12 of 39** | 0 of 39 | 0 of 39 |
| 3. Early stopping, no `else` | 0 of 39 | 0 of 39 | 0 of 39 |
| 4. Version 2 with its two branches in the opposite order (our addition) | 0 of 39 | 0 of 39 | 0 of 39 |
| Mini-batches from NumPy's global random generator | **33 of 36** | **33 of 36** | **33 of 36** |
| Control: the same training, batches rebuilt from the step number | 0 of 36 | 0 of 36 | 0 of 36 |

A wrong restart gives no error and no warning.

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
forgotten one and the result is right again. So the harmful crashes are those between the last
improvement and the stop. Those are the last `patience` saves of every run: 4 for each of the
3 seeds. A larger `patience` means more of them.

**"Wrong" means different from the run without a crash.** It does not always mean a worse model.
After these crashes training stopped later (16 to 21 updates in place of 13 to 15). With seeds 11
and 29 the returned model had a slightly *lower* validation loss, because it was trained longer;
with seed 47 it was higher.

**The order of the branches matters too.** Version 4 is version 2 with the "no improvement" branch
written first, and it passes. So "the stop check is inside a branch" is not enough to trigger the
problem in this program: the improvement also has to be in the branch that Pythia does not look at.

**How this relates to published code.** Two public packages show that both styles are in use:
[early-stopping-pytorch](https://github.com/Bjarten/early-stopping-pytorch) sets a flag that the
training loop checks afterwards (closest to version 1), and
[PyTorch Ignite](https://github.com/pytorch/ignite/blob/master/ignite/handlers/early_stopping.py)
checks inside the "no improvement" branch, which it writes first (closest to version 4). We only
read their code. We did not run either of them through Pythia, and neither is written like
version 2.

**What was predicted.** The answer to our proposal predicted, before any run, that version 1 would
be right and version 2 wrong. Both are confirmed.

## NumPy's global random generator

`np.random.seed(seed)` is called once before the loop and every update draws its mini-batch with
`np.random.randint`. The position of that generator is kept inside NumPy, not in a variable of the
training function, so neither Pythia nor Locals saves it. A restart runs the lines before the loop
again, which seeds the generator again, and training continues with the *first* batches in place of
the next ones. Only a crash after the last save is harmless, because no update is left: that is the
other 3 of 36.

This is a limit of saving local variables, not a mistake in Pythia's analysis, and our patch does
not change it. The control program draws each batch from a generator rebuilt from the seed and the
step number. Nothing outside the function has to be remembered, and all restarts are right. None of
the measured programs in `model-lab/` has this problem: the forest and the deep Q-network rebuild
their generators from a seed, and the decision trees keep their random state in a variable that is
saved.

## How the crashes are made

- Three seeds (11, 29, 47); small made-up data; at most 60 updates and `patience` 4 for early
  stopping, 12 updates for the random generator.
- Every attempt is a separate process, killed with `SIGKILL` right after save number *k* has
  returned, then restarted, for every *k*.
- A crash counts only if the process was killed, the file on disk holds save *k*, and the restart
  loaded it and continued with the next update. All 456 crashes per Pythia version are valid.
- After a `break` the stopping update is not saved, so a restart after the last save repeats that
  one update. Without a crash, every generated program stops at the same update as the original.
- For speed the processes are forked from one parent. As a check, the first and the last crash of
  seed 11 are repeated with `tools/strict_last.py`, which starts a new Python each time: 24 of 24
  agree.

`tests.py` fails if a crash is not valid, if the versions differ in more than the end of the loop,
or if any count differs from [`expected.json`](expected.json). Those counts were copied from the first
run, so they only show that later runs agree with it. What was written down before the first run is
whether each program would be right or wrong (`PREDICTED` in `tests.py`).

## Reproduce

Docker with the image of this repository, from Git Bash. One to two minutes each:

```
targeted-tests/run.sh          # the tests above
targeted-tests/run.sh quick    # the earlier quick check
```

The quick check also contains small gradient-boosting and t-SNE loops. Both passed every crash.
They were not developed further: they ran on 400 rows for 6 updates, which is too small to say
anything about savings in general.
