# Targeted tests: results

Written by `tests.py table` from `baseline.json` and `fixed.json`. Do not edit by hand.
Code: commit `ba45bec2b6be`. Image: `sha256:63e3e9579fa0`.

Each cell is the number of crashes after which the restart returned a **wrong** result, that is, one
different from the run without a crash. All restarts finished normally and printed no warning.

## Early stopping

| Program | Pythia 7105170 | Locals | Patched Pythia (experimental) | Pythia 7105170 saves |
|---|---:|---:|---:|---|
| 1. Stop check after the `if`/`else` | 0 of 39 | 0 of 39 | 0 of 39 | `best`, `best_loss`, `wait`, `weights` |
| 2. Stop check inside the `else` | 12 of 39 | 0 of 39 | 0 of 39 | `wait`, `weights` |
| 3. No `else` | 0 of 39 | 0 of 39 | 0 of 39 | `best`, `best_loss`, `wait`, `weights` |
| 4. (extra) Version 2 with its branches in the opposite order | 0 of 39 | 0 of 39 | 0 of 39 | `best`, `best_loss`, `wait`, `weights` |

## Random generator

| Program | Pythia 7105170 | Locals | Patched Pythia (experimental) | Pythia 7105170 saves |
|---|---:|---:|---:|---|
| Batches from NumPy's global generator | 33 of 36 | 33 of 36 | 33 of 36 | `weights` |
| Matched control: the same batches, drawn before the loop | 0 of 36 | 0 of 36 | 0 of 36 | `weights` |
| Restart-safe design: batches rebuilt from the step number | 0 of 36 | 0 of 36 | 0 of 36 | `weights` |

## Exploratory: found by an outside review

| Program | Pythia 7105170 | Locals | Patched Pythia (experimental) | Pythia 7105170 saves |
|---|---:|---:|---:|---|
| Version 2 with a minimum improvement of 0.01 (seed 13) | 5 of 15 | 0 of 15 | 0 of 15 | `wait`, `weights` |

## The wrong restarts of early stopping (Pythia 7105170)

| Program | Seed | Updates without a crash | Saves | Wrong after save | Stopped at another update | Best validation loss, correct | Returned after those crashes | Updates until the stop after those crashes |
|---|---:|---:|---:|---|---:|---:|---|---|
| 2. Stop check inside the `else` | 11 | 15 | 14 | 11, 12, 13, 14 | 4 | 0.4811 | 0.4666, 0.4666, 0.4666, 0.4666 | 21, 21, 21, 21 |
| 2. Stop check inside the `else` | 29 | 14 | 13 | 10, 11, 12, 13 | 4 | 0.5049 | 0.4983, 0.4983, 0.4983, 0.4983 | 20, 20, 20, 20 |
| 2. Stop check inside the `else` | 47 | 13 | 12 | 9, 10, 11, 12 | 4 | 0.6003 | 0.6017, 0.6017, 0.6017, 0.6035 | 16, 16, 16, 19 |
| Version 2 with a minimum improvement of 0.01 | 13 | 16 | 15 | 6, 12, 13, 14, 15 | 5 | 0.5051 | 0.5430, 0.4992, 0.4958, 0.4867, 0.4867 | 11, 17, 18, 22, 22 |
