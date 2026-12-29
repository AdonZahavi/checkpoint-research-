# Small loops for `verification/loop_test.py`

Each file is a small logistic regression, so the wrong results are easy to look into. From the top folder, with
`ORIGINAL_PYTHIA` and `RUNNING` set as in `run.sh`:

    python verification/loop_test.py verification/second-check/small-programs/loops.py --versions strict,static,running,locals --out found.json
    python verification/loop_test.py verification/second-check/small-programs/loops.py --only n1_data_loader

`a_new_mark` and `d_own_generator_new_mark` use `@new` wrongly: the helper changes a random generator. They don't count as faults of Pythia.

`python-3.12.16.diff` is only needed on Python 3.12.16. Use it in the folder `pythia-1.5`: `patch -p1 < python-3.12.16.diff`.
