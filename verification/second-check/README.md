# A second check of Pythia 1.5

December 28, 2026. The ten tests of `verification/run.sh`, run again on another computer: strict and static at commit 9e452ac, the running check at bb9e2a2, the original at 7105170, all
unchanged, on Python 3.12.3. Then 24 small programs that look for wrong results.

## In short

- **The results can be repeated.** Tests 1 to 4, 6 to 8 and 10 gave the same counts and checkpoint sizes as before. Test 5 gave the same order,
  but the running check took 3.6 times the original's time per save in both of my runs, and 4.6 before.
- **All three versions pass the ten tests.** Strict has the original's variables, sizes and failures in tests 1 to 4 and 10, and its time in test 5.
  Static and the running check choose the original's variables, and have no wrong result in the ten tests, including ten new library loops (test 9).
- **In 4 of the ten new loops the checkpoint was not used** after the crash, and the training started again.
- **Outside the ten tests, both can be wrong without an error**, in small but ordinary loops, for example with a data loader that shuffles. I found 13 such programs for
  static and 11 for the running check (section 2). These are worth repairing.
- **Pythia 1.5 doesn't start on Python 3.12.16**, the version in the Docker image of `model-lab`.

## 1. The ten tests

| | Strict | Static | Running check |
|---|---|---|---|
| Same variables as the original (test 1) | 21 of 21 | 21 of 21 | 21 of 21 |
| Correct crashes, tests 2 to 4 | 193 of 208, the same count as the original | 208 of 208 | 208 of 208 |
| Time per save (test 5), original = 1, first run | 1.0 (0.9 to 1.1) | 2.0 (1.5 to 3.6) | 3.6 (2.5 to 7.8) |
| ... second run | 1.0 (1.0 to 1.1) | 1.9 (1.5 to 3.6) | 3.6 (2.6 to 7.9) |
| ... with 20 times more rows, first run | 1.0 (1.0 to 1.1) | 1.6 (1.2 to 2.0) | 3.1 (1.8 to 3.8) |
| ... with 20 times more rows, second run | 1.0 (1.0 to 1.0) | 1.5 (1.2 to 1.9) | 2.7 (1.9 to 3.8) |
| Extra memory per save (test 5), original = 1, both runs | 1.0 | 1.3 | 1.6 |
| ... with 20 times more rows, both runs | 1.0 | 1.6 | 1.7 |
| Extra bytes per save against the original, test 2 | 0 | 37 to 179 | 39 to 181 |
| ... test 3 | 0 | 37 to 46 | 39 to 51 |
| ... test 4 | 0 | 40 to 2,673 | -17 to 2,682 |
| ... test 10 | 0 | 37 to 45 | 39 to 50 |
| Correct crashes, tests 7 and 8 | 60 of 229, 3 loops refused | 252 of 252 | 252 of 252 |
| Smaller than Locals, test 7 and test 8 | 11 of 13, 8 of 13 | 7 of 14, 6 of 15 | 11 of 14, 15 of 15 |
| New loops (test 9): correct | 2 | 6 | 6 |
| ... started again from the beginning | 7 | 4 | 4 |
| ... refused or stopped with an error | 1 | 0 | 0 |
| ... wrong | 0 | 0 | 0 |
| Larger data: correct crashes (test 10) | 36 of 36 | 36 of 36 | 36 of 36 |

Test 6: 87, 38 and 43 ok, 0 failed. Tests 2, 4, 7 and 8 ran at the same time. They don't measure time. Every failure, with its save and message, is in `failures.md`.

**Test 5.** I ran it twice, because the running check differs from the earlier measurement (3.6 and 3.6, before 4.6). Static is close (2.0 and 1.9, before 2.1). I don't know the reason for the
difference; another computer is one possibility. One run takes about 21 minutes: 12 for the first part and 9 for the second. Nothing else was started on the computer meanwhile.
The test needs more than 64 MB in `/dev/shm`, which is all that Docker gives by default. With 64 MB the second part stops at loop 14 (Locals, 35 MB per save) with
`No space left on device`. This happened to me once, and I repeated that part with `--shm-size 2g`.

### Test 9

The list was written down before the first try (`ten-loops-chosen-before.md`). Each cell has the outcome after all crashes, and the mean bytes per save.

| | Loop | Static | Running check | Locals |
|---|---|---|---|---|
| 1 | hmmlearn, hidden Markov model | correct, 24,195 | correct, 1,548 | correct, 1,109 |
| 2 | MiniSom, one row at a time | correct, 29,654 | correct, 4,078 | **wrong**, 3,820 |
| 3 | MiniSom, all rows | correct, 28,819 | correct, 3,212 | **wrong**, 6,462 |
| 4 | mlxtend, perceptron | started again, 27,365 | started again, 5,386 | started again, 5,465 |
| 5 | mlxtend, softmax regression | started again, 37,481 | started again, 12,992 | started again, 25,833 |
| 6 | mlxtend, neural network | started again, 41,118 | started again, 16,268 | started again, 132,681 |
| 7 | mlxtend, K-means | started again, 23,753 | started again, 1,496 | started again, 3,546 |
| 8 | TensorLy, CP decomposition | correct, 34,133 | correct, 2,694 | correct, 2,939 |
| 9 | TensorLy, robust PCA | correct, 378,213 | correct, 346,803 | correct, 260,241 |
| 10 | TensorLy, regression | correct, 4,108 | correct, 1,439 | correct, 41,820 |

- **Why four loops start again.** mlxtend stores the start time in the model (`self._init_time = time()`) before the loop. So the arguments differ after a restart, and the
  checkpoint is ignored without a message. With a clock that stands still, all 30 crashes recover in both versions (`output/9-same-clock`). The README names this limit. In
  practice it cost 4 of 10 loops. A message such as "a checkpoint for this function exists, but it doesn't fit" would help the user.
- **Static writes the training data.** In loops 1 to 9 it lists the data among the values that may change, mostly because it can't read methods called on `self`. By the
  rule in `summary.py`, static is smaller than Locals in 2 of 8 loops, and the running check in 6 of 8.
- **With 10 times more rows** the outcomes of static and the running check are the same. Locals is then also wrong in loop 1, after 2 of 8 crashes.
- Strict stops in loop 8 without any crash: `UnboundLocalError` for `acc_fail`, a name that has no value yet.

### Python version

On Python 3.12.16 every loop is refused with `found 0 loop heads in the bytecode`. `flow` in `analysis.py` looks for the loop at the position of the word `for`, and there Python
gives the position of what stands after `in`. The line could accept both positions (`small-programs/python-3.12.16.diff`).

## 2. Wrong without an error

I read the code of Pythia 1.5, wrote small programs for the places that looked doubtful, and ran them with `verification/loop_test.py`. They are in `small-programs`. Each is a logistic
regression. "Wrong" means that the restarted run finished normally and returned another result. **The programs were chosen to find problems, so the
counts are not a failure rate.** The original refuses all of them.

| What the loop does | Program | Static | Running check | Locals |
|---|---|---|---|---|
| **Goes through an object that changes when it is read** | | | | |
| A data loader of our own, which shuffles with its own generator | `n1_data_loader` | wrong | wrong | right |
| The same with NumPy's global generator | `n2_data_loader_global_random` | wrong | right | wrong |
| `zip(range(batch), stream)` with `itertools.cycle` | `n3_cycle_and_zip` | wrong | wrong | right |
| `for ... in enumerate(stream)` with `break`, where `stream` is an iterator | `n8_named_iterator` | wrong | wrong | right |
| **Uses `with` on an object that changes itself** | `n4_context_manager` | wrong | wrong | right |
| **Gives a function to library code** | | | | |
| `cg(..., callback=history.append)` from SciPy | `n5_scipy_callback` | wrong | wrong | right |
| `list(map(change, parameters, gradients))` | `5_map_in_place` | wrong | wrong | right |
| **Entries in the table of library calls** | | | | |
| `np.array(x, copy=False)`, then changed in place | `n6_array_without_copy` | wrong | wrong | right |
| `np.nan_to_num(x, copy=False)` | `2_nan_to_num_in_place` | wrong | wrong | right |
| `x.dot(weights, prediction)`, which writes into `prediction` | `1_dot_with_output` | wrong | wrong | right |
| `batches.get()` on our own class | `4_batches_get` | wrong | wrong | right |
| Random numbers from `scipy.stats` | `3_scipy_random_numbers` | wrong | right | wrong |
| **The same training runs twice in one program, with global random numbers** | `n9_same_call_twice` | wrong | wrong | wrong |

In `n9` the crash is in the second training. After the restart, the first training finds that checkpoint and continues from it, because both calls have the
same arguments. Counting the calls of a function, and adding the number to the name of the checkpoint, could repair it.

Two programs are not counted, because their `@new` note is wrong: the helper changes a random generator. `d_own_generator_new_mark` changes one that it receives, and is wrong in
both versions. `a_new_mark` uses NumPy's global one, and is wrong in static and in the original. Pythia follows the note, as documented. A warning in the README would still help.

Nine more programs: seven are right in both versions. Two are wrong and belong to the known limit "global variables aren't saved": Python's own `random`
(`f_python_random`) and a dictionary at the top of the file (`g_module_variable`).

**Possible repairs** (I repaired nothing): `Function.block` and `Function.statement` in `analysis.py` could treat the object in `for` and `with` as changed,
unless it is a known harmless type. The same goes for `zip`, `enumerate`, `list` and `map` in `effects.py`, and for functions given to library code. This can
make some checkpoints larger.

**Strict.** On our program with early stopping and the check inside the `else`, it saves `best` and
`best_loss` too, and is right after all 8 crashes. The original is wrong after 2 of them (`early_stop_check_in_else`). So "behaves exactly like the original" in `VERSIONS.md` holds for the tested programs only.

## 3. Files, and how to run them

- `failures.md`: every failure in the ten tests, with its save and message.
- `ten-loops-chosen-before.md`: the list for test 9, written before the first try. `new_loops.py`: these ten loops.
- `small-programs`: the programs of section 2, with their results.
- `output`: the full output of the ten tests. The second run of test 5 is in `output/5-second-run`.

Set `ORIGINAL_PYTHIA` and `RUNNING` as in `verification/run.sh`. The ten loops also need `hmmlearn==0.3.3 mlxtend==0.23.4 tensorly==0.10.0 MiniSom==2.3.6`. From the top folder:

    python verification/loop_test.py verification/second-check/new_loops.py
    python verification/loop_test.py verification/second-check/small-programs/loops.py
