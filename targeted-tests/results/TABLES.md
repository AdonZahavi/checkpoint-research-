# Targeted tests: results

Written by `tests.py table` from `baseline.json` and `fixed.json`. Do not edit by hand.
Code: commit `313d8fbe4cbf`. Image: `sha256:63e3e9579fa0`.

Each cell is the number of crashes after which the restart returned a **wrong** result.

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
| Control: batches rebuilt from the step number | 0 of 36 | 0 of 36 | 0 of 36 | `weights` |

## What goes wrong in version 2 (Pythia 7105170)

| Seed | Updates without a crash | Saves | Wrong after save | Best validation loss, correct | Returned after those crashes | Updates until the stop after those crashes |
|---:|---:|---:|---|---:|---|---|
| 11 | 15 | 14 | 11, 12, 13, 14 | 0.4811 | 0.4666, 0.4666, 0.4666, 0.4666 | 21, 21, 21, 21 |
| 29 | 14 | 13 | 10, 11, 12, 13 | 0.5049 | 0.4983, 0.4983, 0.4983, 0.4983 | 20, 20, 20, 20 |
| 47 | 13 | 12 | 9, 10, 11, 12 | 0.6003 | 0.6017, 0.6017, 0.6017, 0.6035 | 16, 16, 16, 19 |
