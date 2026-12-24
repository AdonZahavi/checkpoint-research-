# Outside reviews of the model tests, and what we changed

In December 2026 an independent reviewer (another AI model, working only from our code, result
files and notes) audited the nine new programs, and then reviewed our changes a second and a third time. This
page lists its findings in our words, whether we agree, and what we did. Sections 1 to 6 are the
first review; the second and third reviews are at the end. Every number cited here is in
[RESULTS.md](../RESULTS.md), which is generated from the result files.

**Bottom line.** The reviewer reproduced the headline rows of our tables from the raw trials (with
a few rounding corrections) and found no wrong update equation. It confirmed both Pythia bugs we
had found. Its most important point:
**our ALS result is a failure case, not a saving**: Pythia's small ALS checkpoint lets a restart
succeed and still return a wrong model. We agree, and we now show ALS twice: with the pinned Pythia
(flagged as failing) and with the patched Pythia (passing, larger checkpoint).

The second and third reviews looked at our own additions. Both times they found a program that
our proposed patch breaks, and gaps in our check scripts. The patch is now marked experimental,
and the checks were rebuilt around one list of expected cases.

## 1. Did we follow Or's method?

*Finding:* yes for the core comparison; the fourth mode, the extra data and the extra crash tests
are extensions and should be called that. Some reported fields were misleading: DQN rows showed
`train_rows = 5` (the length of its configuration vector); ALS's 75/25 split holds only in
expectation; LoRA's teacher threshold is taken before the split.

*We agree.* [NEW-MODELS.md](NEW-MODELS.md) now separates "same as Or" from "added", and lists
each program's limits. `bench.py` records DQN's size as `memory_capacity`; the tables say
"memory capacity" for DQN.

## 2. Are the programs right?

*Finding:* no wrong equation; some checks were weaker than claimed: features checked only with the
same helper (polynomial), checks of the reference instead of the real run (HMM likelihood, ALS
objective), first-step gradients where LoRA's adapters are still zero, "identical to scikit-learn's
tree" when only some fields were compared, and one `@new` helper (`als.columns`) that can return
a view of its input.

*We agree, and added* (`tools/extra_reference_checks.py`, `tools/helper_contracts.py`):

- polynomial features equal to scikit-learn's `PolynomialFeatures` (difference 0) and to a
  hand-computed row;
- a late gradient step (update 21 for logistic and polynomial, 6 for LoRA, when its adapters are
  no longer zero) that agrees with numerical derivatives within tolerance on a second subset of
  rows (the measured errors are in RESULTS.md section 9);
- the HMM likelihood (updates 0 to 15) and the ALS objective (sweeps 1 to 15) along the **actual**
  training run: never worse;
- every `@new` promise checked on **every call that a full training run makes**, for all twelve
  programs, also with column-major inputs. `als.columns` now returns `matrix.T.copy(order="C")`; the check catches the
  old version on column-major input and passes the new one. (On our inputs the old version never
  returned a view; ALS is re-measured anyway.)

Wording now says "the same node count, children, features, thresholds, class shares and
predictions" for the trees.

Not done: tree edge cases with tied splits and constant columns (a root-only tree is now tested),
hand-computed DQN transitions.

DQN question (does a reset at the 200-move limit still use the next state's value?): yes, by
design: only a real ending (`record[10] > 0`) stops the bootstrap, a time limit does not, which is
the usual convention.

## 3. Are the saved variables right, and do the crash tests test anything?

*Finding:* every selection checked by hand; ALS is wrong after the last save (high). The
hand-packed tree checkpoint is *one* exact representation, not a proven minimum. Most of Or's
interruptions of the trees fall after the tree is complete (so they test idle updates), and none of
the DQN ones reaches the memory overwrite. "50/50 passed" hides how many runs really restored
something.

*We agree.* We added `tools/targeted_kills.py`: kills before the root's children, in the middle of
growth, before the last node and right after it, on two datasets and a root-only tree, for both
tree programs in all three checkpoint modes; and for DQN at capacity 256, kills around the target
copies (24-26, 149-151, 199-201) and the start of overwriting (255-257). RESULTS.md section 4 now
counts, from the files, how many scenarios loaded a snapshot and how many loaded while work remained.

## 4. Are the numbers right?

*Finding:* the headline rows reproduce; a few hand-typed cells were rounded twice; one tree
table was correct for its own (earlier, three-mode) campaign but stood next to numbers from the
later four-mode campaign; the packed-tree time comparison divided two medians instead of pairing
runs.

*We agree.* All tables are now generated by `tools/make_tables.js`, with one rounding, the paired
ratio, and the three averaging rules side by side. The tree numbers are all from the four-mode
campaign; the earlier three-mode tree campaign is not mixed in.

## 5. Are the two bugs real?

*Finding:* both are real. Bug 1 should be described precisely: it happens *after the last
successful save, when the saved iterator is exhausted, while the snapshot is still present*. The
first last-save test had two weak points: a failed write could look like a kill after success, and
`zip` could hide a missing part.

*We agree.* `tools/strict_last.py` replaces the first test: it kills on the normal entry to the
loader's exit (after the last commit, before cleanup), checks the snapshot (its index, the exhausted
iterator, its size against the size log), requires exactly one load and zero updates after the
restart, and compares the container, every part's shape, dtype and raw bytes, and the predictions.
Bug 1's fix is in [PROPOSED-PYTHIA-FIXES.md](PROPOSED-PYTHIA-FIXES.md), item 1 (changed again after
the second review, see below). The pinned
Pythia's K-Means failure is now reproduced in the pinned image with a saved record
(`results/campaign-*/pythia-fix-tests/baseline.json`). Bug 2 is shown by a small failing program
(`pythia-fixes/tests/no_docstring.py`) instead of the DQN draft that no longer exists.

## 6. Other risks

| Finding | What we did |
|---|---|
| The runner wrote into the existing output folder and could hide a failed step | `run_campaign.sh` writes a new folder per run, stops at the first failure, records the image ID, the source commit and a completion marker. Result files written from now on carry code fingerprints; so far these are only the two ALS re-measurements (the second review checked that they match the code). The older result files have none, so the campaign now measures every checkpoint size in them again with the committed code and requires all of them to be identical (`tools/verify_bytes.py`). Their times cannot be checked this way. |
| "Exact" meant equal array values, not equal bits | The new tests compare raw bytes. Or's harness check is described as "exact array-value agreement". |
| The savings depend on how each program is written (the named feature matrix, transposes, forward/backward tables) | Stated in NEW-MODELS.md and in the summary. We did not add alternative layouts of the new programs (Or's style audit does this for his). |
| DQN's memory is mostly empty | Stated with the table: both modes save the whole buffer. |
| Timing differences are small and vary by seed | Reported as medians with quartiles, described as spread on one laptop, not confidence intervals. No-checkpoint time and total bytes per run are in RESULTS.md section 3. |

## The second review (2026-12-24), of the changes above

| Finding | Do we agree? | What we did |
|---|---|---|
| **Fix 1 was wrong in one case.** Two names for one array, only one rebound in the loop: the pinned Pythia restarts correctly, our patch returned a wrong array after the last save | Yes; reproduced in the pinned image, in a separate run with the earlier patch. That run is not archived: the campaign holds only the pinned Pythia and the current patch | The patch now also saves live names that share an object with a saved name (part 1b). New tests `shared_array.py`, `shared_list.py` |
| A loop body that ends in `if`/`else`: a change in one branch is missed, on both versions | Yes; reproduced. This is a third Pythia bug | Fix proposed (item 3 of the fixes page) and test `branch_write.py` |
| NumPy views lose their link on restart, on both versions and in Locals | Yes; reproduced | **Not fixed.** Documented as item 4, with three small programs kept as expected failures |
| (Our own extra probe after this review: ten more small loop shapes, pinned against patched) | | Four more shapes that fail with the pinned Pythia pass with the patch (they are further cases of items 1 and 3; this one-off probe is not kept as a script). Two view programs showed something new and are now in the campaign: `view_in_loop.py`, and **`rebind_view.py`, which is right with the pinned Pythia and wrong with the patch** (item 4) |
| The loop-head successor with the smallest label is not always the body | Yes | The patch now uses every successor and stops if one has no information |
| Nested marked loops overwrite the loader; `break` replays an earlier update | Not tested by us | Listed as item 12 of the fixes page |
| Every check script could record a failure and still exit successfully, so the runner could print "all steps passed" | Yes | Each script now knows its expected outcomes (including the expected failures of the pinned Pythia) and exits with an error on anything else, on a missing case, or on a test that did not run as planned. A failed campaign gets no completion marker. (The third review showed that this was still incomplete; see below.) |
| A newer "quick" campaign made the table generator drop the ALS rows and still say twelve programs | Yes; this was a real bug | A quick campaign gets a different marker. `tools/make_tables.js` accepts only a full campaign, checks every expected file, program, mode and case before writing, and counts the scenarios it reports. (Also still incomplete at that point; see below.) |
| The strict test's prediction flag for the two small programs was a constant | Yes | Marked "not applicable" for the small programs; their returned parts are compared |
| Targeted kills: check one trace entry per update and the container type | Yes | Added |
| Fresh-storage check: one helper is never called in training; a reused output buffer would be missed; "checked on every call" was too strong | Yes | The script reports how many helpers and calls it saw, lists the never-called one, compares each result with the previous result of the same helper, also checks that a run leaves its inputs unchanged, and the wording now says what was observed |
| The campaign folder could be reused; the patch tool deleted an existing target folder | Yes | The runner refuses an existing folder; the patch tool refuses an existing target |
| Wording: 8,192 is the size before the split; "11-13 ms per save" was not supported; rule A uses 124 of 127 tree saves; "33 of 35 files identical", not "all others" | Yes | Corrected in the generator and the documents; the per-update time is now computed from the data and described as extra time, not save time |
| Labels of the examples that ship with Pythia | Yes | They are now called "upstream" everywhere |

The reviewer could not use Docker, so it ran its new counterexamples on Windows with its own
stand-ins for two libraries. We re-ran its four main ones (shared array, shared list, branch,
view) in the pinned image and got the same outcomes; they are part of the campaign now (RESULTS.md
section 8). Its other probes (nested loops, `break`, `for`/`else`) we did not repeat.

## The third review (2026-12-24), of the changes after the second

| Finding | Do we agree? | What we did |
|---|---|---|
| **A second name for an argument:** right with the pinned Pythia, wrong with our patch after the last save | Yes; reproduced in the pinned image | Test `param_alias.py`, recorded as worse with the patch. Not fixed. Following it up we found that a change made in place to an argument is lost with both versions and in Locals too (`param_write.py`). Item 5 of the fixes page |
| **A name that is needed later but has no value at the first save:** the patched program stops with `UnboundLocalError` in a normal run | Yes; reproduced | Test `unbound_if.py`, recorded as worse with the patch. Not fixed. The pinned Pythia has the same bug when the assignment is in the other branch (`unbound_else.py`, found by us). Item 6. The small-program tests now start with a normal run without interruption |
| Keep the patch experimental | Yes | Said at the top of the fixes page, in the patch tool, in RESULTS.md and in the review guide. We did not extend the patch again |
| Fix 3 uses the right test for structured loops; probes with `continue`, `break` and `try`/`except` | Noted | Items 3 and 12 report these as the reviewer's own runs. They are not in our campaign |
| **A broken restart could be accepted as an expected failure** (equal outputs, no load, not run as planned) | Yes; the most serious gap | Every record now has two separate answers: "the restart ran as planned" and "the result is the same". Every restart must have run as planned, also where a wrong result is expected; only then is the result compared with the expectation |
| Missing, repeated or empty sets of cases could pass (a removed restart, zero targeted kills, a lost memory layout, an empty set of reference checks, the same file missing on both sides, a misspelled program name, a missing repeat), and any exception counted as the expected one | Yes | One list, `tools/expected_cases.json`, names every case and its expected outcome. Every script requires exactly those cases, each once, with the listed exception type or message |
| `export X="$(command)"` in the runner hides a failed command | Yes | The values are assigned and checked first and exported afterwards |
| The table generator accepted campaigns with deleted or altered records, and trusted stored flags and summaries | Yes | `tools/make_tables.js` reads the same list, requires every trial, scenario, kill and test case exactly once, recomputes every verdict, summary and count from the recorded fields, compares the generated files itself, and repeats the size comparison from the new size lists. The runner calls it (`--check`) before it writes the completion marker |
| The new figures in RESULTS.md are right; label the ALS run in section 3; say that the split in section 7 uses all 127 saves | Yes | Done; section 7 also gives the factors while the tree is growing |
| Wording: enforcement was overstated; helper claims should be limited to what was compared; "only ALS and K-Means change" holds for the 35 generated files, not for the small tests; the comparison cannot isolate fix 3; "all pass" needs the ALS exception; the ideas item was too strong | Yes | Corrected in all four documents |
| The earlier reproduction with the first patch is not in the archive | Yes | Labelled as a separate run in the table of the second review |

The reviewer again could not use Docker. Its two new cases were run in the pinned image and gave
the outcomes it reported; they are part of the campaign (RESULTS.md section 8).

**We also tested the checks themselves.** `tools/tamper_tests.js` copies the finished campaign,
alters the copy in one way, and runs the final validation on it. It does this 25 times: most of
the alterations are the reviewer's own examples (deleted kills, a deleted restart in both
reports, a broken restart with equal outputs, deleted timing trials, a failed check with
decreasing values, zeroed counts, missing files), and a few are ours (a changed timing with the
old summary, a size changed by one byte, a result file from another commit). All 25 altered
copies were rejected, and the unchanged copy was accepted. This shows that these 25 gaps are
closed; it does not show that there are no others.

## What is still open (for a stronger study, not needed to report these results)

- The strict last-save test runs on one dataset (2,048) and one seed; seeds 29 and 47 and the
  8,192 case are not run.
- Restart time (loading and replay) is not measured; only training time with saves.
- Timings come from one laptop; important comparisons should be repeated on another day or machine.
- The harness passes the same input arrays to every mode of a trial. We now check that a training
  run leaves its inputs unchanged (dataset 256, seed 11), but the harness itself does not copy them.
- For the trees, the byte averages are dominated by saves after the tree is complete. RESULTS.md
  section 7 now also gives the bytes while the tree is growing, for one seed.
- In `model-lab/output/hmm.json`, the field `train_log_likelihood_last` is the likelihood before
  the 15th update, not after it. The newer check covers updates 0 to 15.
- NumPy views (item 4 of the fixes page), arguments that are changed in place or have a second
  name (item 5), and names that are saved before they have a value (item 6) are not fixed.
  Nested marked loops, `break`, `continue` and exception handling (item 12) are not tested.
- The patch is experimental. It is checked on 12 programs, 6 examples and a dozen small tests;
  that is evidence, not a proof, and three of the small programs are right with the pinned
  Pythia and wrong with the patch.
- The checks are our own scripts testing our own files. The reviewer could not run the pinned
  image, so nobody outside this laptop has rerun the campaign yet.
