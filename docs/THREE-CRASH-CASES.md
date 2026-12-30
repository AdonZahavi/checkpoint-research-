# Three crash cases in Pythia and their fixes

## Summary

Pythia can give a wrong result after a crash in three situations. All three are general code patterns, not properties of K-means. We tried to repair them in a separate copy of Pythia; the original is unchanged. We report the three cases here, but do not propose to add the fixes yet.

- **The fixed copy restarted correctly after all 510 crashes** in our programs for the three cases, the paper’s programs, twelve training programs and sixteen rebuilt scikit-learn loops. The original was wrong after 40 of them.
- **Fixes 2 and 3 are not ready: they can break a program that was right before.** This did not happen in the tests below, but an independent check found five small programs that the original gets right after every crash and the fixed copy gets wrong. They are described under Known limits. The newest version repairs these five, but it can still save far more than the original. Fix 1 did not break any of the five; it has two side effects, described under case 1.
- **In real programs that already worked, the fixes do not save more.** In the paper’s programs, the training programs and the scikit-learn loops, the saved variables are the same and the bytes are equal or lower.
- **They save more where a needed variable was missing.** With 12 weights, that is 26% to 32% more bytes for early stopping and 25% for momentum in a nested loop. With 1,000 weights it is 49% to 61% and 65% to 95%. Without those bytes the result after a crash is wrong.

A marked loop below is a loop with the comment `# type: int`, the one Pythia saves in. An update is one pass through it. Pythia saves at the end of each update.

Each fix has the same number as its case:

| Case | The problem | The fix |
| --- | --- | --- |
| 1 | A crash after the last save: the restart skips the loop, so a variable computed inside it is missing | Fix 1: do not save after the last update, so the restart runs that update again |
| 2 | The marked loop is inside another loop: a variable the next update needs is not saved | Fix 2: check which variables are needed at the start of the loop body |
| 3 | The loop body ends in `if`/`else` or has a `continue`: a change made in only one branch is not saved | Fix 3: look for changed variables at every end of the loop body |

## Case 1: a crash after the last save

**Pattern.** The code after the loop uses a value that the loop computes again in every update. Pythia does not save it, which is right for every update except the last.

K-means written this way is an example:

```python
for i in range(6):  # type: int
    clusters = assign(points, centroids)
    centroids = means(points, clusters)
    # Pythia saves: centroids
return labels(clusters)
```

- Crash after update 3: the restart runs update 4, which computes `clusters` again. The result is right.
- Crash after the save of update 6: no update is left. If the crash comes before the loop ends and Pythia deletes the save, the restart skips the loop, and `clusters` is still empty. The result is wrong.

**How to reproduce it.** The time between the last save and its deletion is short: about 0.14 ms in a small program. Pythia’s own `--fuel` option cannot stop there, because it stops before a save. The process has to be killed right after the last save.

**Fix 1.** Do not save after the last update. A restart then finds the save of update 5 and runs update 6 again, which computes `clusters`. There is one save fewer. For a loop over a range or a list nothing extra is saved. For a loop over enumerate, a dictionary or a set, every save is 66 to 68 bytes larger; the newest version no longer adds these bytes in the enumerate and dictionary programs we ran again. The fix is inside Pythia, in the function that writes the checkpoint. The user’s training loop does not have to change.

### When K-means has this problem

It depends on how the loop is written. The problem does not occur when the code does one of these:

- returns only the centroids
- computes the clusters again after the loop
- stops because it converged, since the loop then ends before a save

### Can fix 1 cause new problems?

Fix 1 changes only what happens after a crash behind the last save. The restart then repeats the last update, exactly as the original does after a crash just before that save. So a program can only get worse if the original already gives a wrong result one moment earlier. We found three such situations:

| Situation | What happens after a crash behind the last save |
| --- | --- |
| The loop adds a line to a file in every update | The last line is written twice |
| The loop uses numpy’s global random numbers | The result is wrong. In the original it is already wrong after every earlier save. A generator kept in a variable is right. |
| Fix 1 is used without fix 2 for a loop inside another loop (case 2) | The result is wrong. With fix 2 it is right. |

Fix 1 alone did not break any program that was right after every crash. In versions up to f68894a it could make a program that already has the problem of case 2 fail at one more moment: an independent check ran 302 programs with nested loops, and 37 wrong ones failed at more moments. Version e0def01 keeps the last save when a needed variable is missing from it, or when the loop changes an input. With it, none of the 302 programs failed at more moments than with the original, but seven other programs still did. The newest version, commit 0681868, repairs these seven: they now fail at the same moments as with the original. It also removes the extra bytes for enumerate and dictionary loops. The price is that a case 1 loop that also changes an input is not repaired, and behaves as with the original. An independent check of this version ran 525 new random programs. None of the 368 that are right with the original became wrong, none failed at more moments, and 56 more programs were right. These are tests, not a proof. In 373 more random programs with fix 1 alone, no crash gave a wrong result where the original was right. Loops with one update, no update, a growing list, a dictionary and a data loader also restart correctly.

## Case 2: the marked loop is inside another loop

**Pattern.** The marked loop is the last statement of an ordinary loop, and a variable is needed by the next update but not after the loop.

```python
total = 0
for r in range(2):
    p = 1
    for i in range(4):  # type: int
        p = p * 2
        total = total + p
        # Pythia saves: total      (p is missing)
return total                       # 60
```

After a crash in update 1, the restart has the right `total` but starts again with `p = 1`. It returns 46 instead of 60. When the restart is a new process, we saw this only after a crash in the first round of the outer loop. In later rounds the restart does not find the save and starts over, and the result is right.

The same happens in training code. With momentum, `velocity` takes the place of `p`:

```python
for r in range(rounds):
    velocity = zeros()
    for i in range(updates):  # type: int
        velocity = 0.9 * velocity - gradient(weights)
        weights = weights + 0.1 * velocity
        # Pythia saves: weights    (velocity is missing)
```

**Cause.** Pythia keeps a variable only if the program still needs it. The function `find_loop_entry` should ask this at the start of the next update. In this pattern it asks at the exit of the loop, where `p` is no longer needed.

**Fix 2.** Always ask at the start of the loop body. Fix 2 needs fix 1, because variables needed only after the loop are then no longer saved.

## Case 3: the loop body has more than one end

**Pattern.** The body ends in `if`/`else`, or contains `continue`, and a variable changes in only one of the branches.

```python
last = 0
for i in range(4):  # type: int
    if i == 0:
        last = 7
    else:
        t = i + 1
    # Pythia saves: nothing        (last is missing)
return last                        # 7
```

After a crash, the restart continues with `last = 0`, and no later update sets it. It returns 0 instead of 7.

Early stopping is a common training loop with this shape:

```python
if loss < best_loss:
    best_loss = loss
    best = weights
    wait = 0
else:
    wait = wait + 1
    if wait == patience:
        break
# Pythia saves: wait, weights      (best and best_loss are missing)
```

**Cause.** Pythia looks for changed variables at the end of the body. With two branches the body has two ends, and `find_loop_end` returns only one of them.

**Fix 3.** Look at every end of the body, and save what changed at any of them.

## How fixes 2 and 3 save a variable

Fixes 2 and 3 save variables that the original does not save. A copy of such a variable can be wrong, as in this program:

```python
def run(x, n):
    b = x                      # b and x are the same array
    for i in range(n):  # type: int
        if i == 0:
            b = x
        else:
            t = i + 1
    x[0] = 7
    return b[0]                # 7
```

If `b` is saved as a copy, then after a restart `b` and `x` are two separate arrays. The change `x[0] = 7` does not reach `b`, and the result is wrong.

The fixed copy therefore saves a link: “`b` is the same array as `x`”. A restart runs the code before the loop again, so `x` exists and `b` can point to it. The rules are:

- An array, list or dictionary that existed before the loop is saved as a link. This also works for a slice such as `x[1:]`.
- If the loop can change it, its content is saved too, and is written back into the same object.
- The content of an input is never saved. The original does not save inputs either, and they can be very large.
- Variables that the original already saves are saved as before.

A link takes about 30 bytes, however large the array is.

## Results: correctness

We killed the program right after an update, restarted it, and compared the result byte for byte with a run that was never stopped. Each such crash and restart is one crash test. A test fails if the program returns a different result after the restart, or stops with an error.

| Programs | Crash tests | Failed, original | Failed, fixes 1 and 2 only | Failed, all three fixes |
| --- | --- | --- | --- | --- |
| Small programs for the three cases (10 runs) | 66 | 24 | 13 (all case 3) | 0 |
| Programs of the paper (5) | 45 | 1 | 0 | 0 |
| Training programs (12) | 129 | 1 | 0 | 0 |
| Rebuilt scikit-learn loops (16, two settings each) | 270 | 14 | 0 | 0 |
| Random programs (755) | about 2,890 | 207 | 45 | 0 |
| Random programs that share arrays, lists and inputs (443) | about 2,340 | 1,048 | 1,115 | 1,075 |

In the first four rows a separate process was killed. For the random programs, an exception that skips the clean-up stood in for the kill. The original’s own 362 tests also pass on the fixed copy.

The last row was made to be difficult. Most of its loops change an input, and no version saves inputs (see Known limits). No program that was right after every crash became wrong. But 137 programs that the original already gets wrong are wrong at one more moment, because of fix 1: a crash behind the last save now gives what the original gives one update earlier.

A separate set of random programs was written to break the links. The original is right after every crash in 272 of them, and so is the fixed copy.

All 16 failures in the paper’s programs, training programs and scikit-learn loops are case 1. Most of them stop with an error; K-means, ALS and t-SNE return a wrong result without one.

## Results: does the fixed Pythia save more?

The concern was that the fixes make Pythia slower because it saves more variables. This is not so for the real programs that already worked. It is partly so for programs of case 2 and case 3, where the original saved too little.

### Programs we already had

The saved variables are the same in all 49 runs of the paper’s programs, training programs and scikit-learn loops. No run writes more bytes. The table shows total bytes for a whole run; Locals is the simple method that saves all local variables.

| Program | Original | Fixed | Locals |
| --- | --- | --- | --- |
| K-means, stops by itself | 5,940 | 5,940 | 68,992 |
| K-means, uses all 6 updates | 1,614 | 1,345 | 18,810 |
| OMP | 4,536 | 3,760 | 22,841 |
| Random forest | 505,709 | 459,323 | 505,789 |
| Neural network (MLP) | 55,615 | 54,026 | 14,682,955 |
| ALS | 22,035 | 20,566 | 20,667,585 |
| LoRA | 28,595 | 27,778 | 111,045,305 |
| DQN | 54,766,889 | 54,584,331 | 58,474,077 |

### Programs where the original misses a variable

| Program | Saved by the original | Added by the fix | Bytes, original | Bytes, fixed | Change |
| --- | --- | --- | --- | --- | --- |
| Early stopping, 3 seeds (case 3) | `wait`, `weights` | `best`, `best_loss` | 3,420 to 3,990 | 4,506 to 5,019 | +26% to +32% |
| Momentum in a nested loop (case 2) | `weights` | `velocity` | 5,094 | 6,360 | +25% |

These programs have 12 weights. With 1,000 weights, the increase is 49% to 61% for early stopping, and for nested momentum 65% with 6 updates in each round and 95% with 60. With 12 weights, one save takes about 0.06 ms instead of 0.04 ms. The added variables are not optional: without them the restart gives a wrong result.

### Effect of each fix

| Fix | Variables saved | Bytes |
| --- | --- | --- |
| 1 | Never changes; a loop over enumerate, a dictionary or a set adds 66 to 68 bytes to each save | One save fewer when the loop uses all its updates |
| 2 | Changes only when the marked loop is inside another loop | 25% more for nested momentum with 12 weights |
| 3 | Changes only when the body has several ends | 26% to 32% more for early stopping with 12 weights |

### Random programs

The original was right in every run of 530 of the 755 random programs. There the fixed copy saves the same variables in 470, more in 29, fewer in 28 and different ones in 3. Only 4 of the 530 write more bytes, at most 132 bytes in a whole run. In the 272 programs written to break the links, the largest increase was 358 bytes.

### Time

We found no measurable slowdown in the real programs. The table shows the fixed copy’s time divided by the original’s, averaged over the programs. For single programs the whole run varies between 0.94 and 1.06, in both directions, which is noise.

| Programs | All saves together | Whole run |
| --- | --- | --- |
| Programs of the paper | 0.97 | 1.00 |
| Training programs | 0.98 | 0.99 |
| scikit-learn loops | 0.96 | 1.00 |

The analysis before the run takes 2% to 7% longer, on average per group. Saves went to memory, not to a disk. The times were measured just before the last change, which stopped saving the content of inputs. That code does not run in these programs.

## Known limits

The three fixes do not make Pythia correct for every possible program. These are the situations we know of.

### New problems caused by fixes 2 and 3

The original is right after every crash in all five programs. Three of them already fail with fixes 1 and 2; the other two fail only when fix 3 is added.

| Situation | Programs | What goes wrong |
| --- | --- | --- |
| The loop swaps the items of a list | 2 | After a restart the two items are exchanged, and the result is wrong |
| A variable holds `d.keys()` | 2 | The program stops with an error at the first save, even without a crash |
| The input is every second row of a bigger table, and a variable is a slice of it | 1 | After a restart the slice is a separate copy, and the result is wrong |

This is the first one, shortened:

```python
c = [1]
d = [2]
total = 0
for e in range(3):
    rows = [c, d]
    for i in range(n):  # type: int
        rows[0] = c
        rows[1] = d
        total = total * 3 + c[0] + i
        rows[0] = d
        rows[1] = c
return total
```

#### The newest version

The results in this document are for commit 7a1e636. The newest version, commit 0681868, repairs the five programs above and two more that were found later. These problems remain, both with fixes 1 and 2 and with all three:

| Situation | What goes wrong |
| --- | --- |
| The outer loop creates a large work array, and the marked loop fills it again in every update | The result is right, but the whole array is saved every time. With 500,000 numbers the run took 1.11 s instead of 0.38 s |
| A program of case 2 whose input is a list of 50,000 lists | Fix 2 does not repair it, because links are used only up to 1,000 objects. It is wrong after 1 of 7 crashes, as with the original |

The first situation is a common way to write numerical code, so it matters most. Fix 3 has the same effect when a large array is replaced in only one branch: 1.15 s instead of 0.23 s.

The larger save is hard to avoid. If each update changes one number of the array instead of filling it again, the array is needed: the original does not save it, and is wrong after 3 of 7 crashes. The fixes are right there. To save less, Pythia would need a new analysis that proves that the old content is never read.

### Limits of the fixes

- **Other types of objects.** The link rule covers arrays, lists, dictionaries, sets and byte arrays. An object of another type that only fix 2 or 3 saves, and that the loop changes, is still saved as a copy. We have no program that fails because of this, but it is possible.
- **An input name that gets a new value.** If the function gives the name of an input another value, Pythia no longer treats it as an input. Its content can then be saved, which can be large.
- **Many small objects.** The objects that exist before the loop are listed once, only in loops that use links. This takes less than 0.01 ms for arrays, but 0.15 s for a list of 100,000 lists.

### Problems that the original Pythia already has

The three fixes do not solve these.

**The loop changes an input of the function.** Pythia never saves the function’s inputs, so after a restart the earlier changes to `x` are lost.

```python
def run(x, n):
    for i in range(n):  # type: int
        x[0] = x[0] + 1
    return x[0]
```

**Two variables share the memory of one array.** After a restart they are two separate arrays, so a change to `b` no longer changes `a`.

```python
a = np.zeros(3)
b = a[:]                       # b is a view of a
for i in range(n):  # type: int
    b[0] = i
return a
```

**Pythia overlooks a line of the program.** This happens in one rare loop shape: an ordinary loop is the last statement of an `if` branch, and the `else` branch ends with `break`. Pythia then misses the line after the `if`/`else`, and does not save the variable that this line changes.

```python
for i in range(n):  # type: int
    if condition:
        for j in range(2):
            d = b
    else:
        break
    b = b + d                  # Pythia can miss this line
```

**Repeated work in nested loops.** When the marked loop is inside another loop, a restart may begin again from the first round of the outer loop. The result is right, but time is lost.

### Not tested

We did not test programs with two marked loops, one inside the other.

## Where to check

[Pull request 5](https://github.com/AdonZahavi/checkpoint-research-/pull/5) holds the changed copy of Pythia and the tests. Its first commit is the exact original (revision 7105170), and the later commits hold the fixes. The setting `PYTHIA_FIXES` turns each fix on or off; all three are on by default. The earlier document [Restarting after the last update in Pythia](https://claude.ai/artifact/6zNQkxCYAibjtSHtuYRQ7B) discusses case 1 and its alternatives in more detail.
