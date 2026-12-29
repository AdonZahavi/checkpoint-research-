# Rounds of repairs on Pythia 1.5

[Alon's second check](../second-check/README.md) found 13 small programs where Pythia 1.5 continued after a crash and gave a wrong result
without an error. We repaired them. Then we wrote new programs, looked for new wrong results, repaired those and ran everything
again, until two rounds in a row found nothing.

Each program is a short training loop with 12 updates. It is killed after up to six different saves, started again, and its result
is compared bit by bit with a run without checkpoints.

| Round | What the programs do | Programs | Wrong when first run |
|---|---|---:|---:|
| 1 | Alon's small programs | 25 | 14 |
| 2 | many ways to write a training loop | 50 | 7 |
| 3 | the same, less common | 39 | 2 |
| 4 | realistic training scripts | 33 | 1 |
| 5 | iterators, properties, text buffers, functions made inside a function | 48 | 5 |
| 6 | objects inside lists and dicts, operators of own classes | 40 | 6 |
| 7 | ordinary training of many models | 38 | 0 |
| 8 | data loaders, metrics, pandas, sparse matrices | 48 | 3 |
| 9 | data kept in very unusual places | 55 | 18 |
| 10 | typical course projects and code of papers | 35 | 0 |
| 11 | the loop inside a method of a trainer, an agent or an own scikit-learn model | 19 | 0 |

    python verification/repair-rounds/check.py            # all rounds, about 6 minutes
    python verification/repair-rounds/check.py 10 11      # two of them

It needs the packages of `outside-loops/requirements.txt` and pandas. `results.txt` is the output with the repaired version.

## What is still wrong

Data that is kept outside the variables of the function is not saved, and the result after a crash is wrong. The original Pythia has
the same limit. In these programs it is a global variable, a class attribute, an attribute of a function, a default value that changes,
or a function with a cache. If the loop changes a global variable in plain sight, Pythia 1.5 now gives a warning.

In two of Alon's programs `@new` stands on a function that does change something. The original trusts `@new` too, and is wrong as well.

## What is refused

Some programs stop with an error before the first update or at the first save. Nothing wrong is written, but there is no checkpoint either: a
Python generator that lives through the loop, `match`, a class made inside the function, a nested function with `nonlocal`, and a few
kinds of objects that Python can't write to a file.
