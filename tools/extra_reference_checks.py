"""Extra correctness checks of the model code that the audit asked for (its section 2).
These check the models, not Pythia; they do not change any measured program.

1. Polynomial features: poly.expand against scikit-learn's PolynomialFeatures(degree=2,
   include_bias=False) on the real case, and against a hand-computed row.
2. Late gradient steps: for logistic, poly and LoRA, the change made by update k+1 (k = 20 for
   the regressions, 5 for LoRA, so the LoRA "up" factors are no longer zero) must equal
   -rate x the numerical derivative of the loss at the state after k updates (central
   differences, every parameter), on a second subset of rows (rows 16-47).
3. HMM: the training log-likelihood of the actual trained parameters after 0, 1, ..., 15
   updates (not the reference's) must never decrease (Baum-Welch guarantees this).
4. ALS: the actual training objective (squared error on observed entries + ridge penalty)
   after 1, 2, ..., 15 sweeps must never increase (each half-sweep is an exact minimisation).
   (Before the first sweep there are no user factors yet, so sweep 0 is not part of this check.)

The numerical-derivative checks show agreement within a tolerance (relative error below 1e-5);
the measured errors are in the output file. The script exits with an error if a check fails.

Usage (inside the pinned image): python tools/extra_reference_checks.py <out.json>"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.preprocessing import PolynomialFeatures

LAB = Path("/repo/model-lab")
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from expected import EXPECTED  # noqa: E402


def numerical_gradient(loss, params, eps=1e-5):
    grads = []
    for index, p in enumerate(params):
        g = np.zeros_like(p)
        for position in np.ndindex(p.shape):
            up = [q.copy() for q in params]
            down = [q.copy() for q in params]
            up[index][position] += eps
            down[index][position] -= eps
            g[position] = (loss(up) - loss(down)) / (2 * eps)
        grads.append(g)
    return grads


def step_error(run, args, k, rate, loss):
    """Largest |actual change - (-rate x numerical gradient)| relative to the largest change."""
    before = run(*args[:-2], k, rate)
    after = run(*args[:-2], k + 1, rate)
    grads = numerical_gradient(loss, [np.array(p, dtype=float) for p in before])
    expected = [-rate * g for g in grads]
    actual = [a - b for a, b in zip(after, before)]
    scale = max(np.abs(a).max() for a in actual)
    return max(np.abs(a - e).max() for a, e in zip(actual, expected)) / scale, scale


def main(out):
    import hmm, als, logistic, lora, poly
    from cases import make_case, hmm_log_likelihoods, lora_forward
    report = {}

    # 1. polynomial features
    args, _, _ = make_case("poly", "real", 11, 35)
    x = args[0]
    ours, theirs = poly.expand(x), PolynomialFeatures(degree=2, include_bias=False).fit_transform(x)
    hand = poly.expand(np.array([[2.0, 3.0]]))
    report["poly features"] = dict(
        shape=list(ours.shape), max_difference_vs_sklearn=float(np.abs(ours - theirs).max()),
        hand_row=hand.tolist(), passed=bool(ours.shape == theirs.shape and np.allclose(ours, theirs, rtol=0, atol=1e-12)
                                            and hand.tolist() == [[2.0, 3.0, 4.0, 6.0, 9.0]]))

    # 2. late gradient steps on rows 16-47
    rows = slice(16, 48)
    for model, k in (("logistic", 20), ("poly", 20), ("lora", 5)):
        args, _, _ = make_case(model, "2048", 11, 35)
        rate = args[-1]
        if model == "lora":
            tokens, y = args[0][rows], args[1][rows]
            frozen = args[2:6]
            args = (tokens, y) + tuple(args[2:])

            def loss(params, tokens=tokens, y=y, frozen=frozen):
                p, t = lora_forward(params, tokens, frozen).ravel(), np.ravel(y)
                return -np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))
            run = lora.run
        else:
            xs, y = args[0][rows], args[1][rows]
            args = (xs, y) + tuple(args[2:])
            features = poly.expand(xs) if model == "poly" else xs

            def loss(params, features=features, y=y, model=model):
                z = features @ params[0] + params[1]
                if model == "poly":
                    return 0.5 * np.mean((z - y) ** 2)
                p = expit(z)
                return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            run = poly.run if model == "poly" else logistic.run
        error, scale = step_error(run, args, k, rate, loss)
        report[f"{model} update {k + 1}"] = dict(relative_error=float(error), largest_change=float(scale),
                                                passed=bool(error < 1e-5))

    # 3. HMM likelihood along the actual training run
    args, _, _ = make_case("hmm", "2048", 11, 15)
    obs = args[0]
    values = [float(hmm_log_likelihoods(hmm.run(*args[:-1], k), obs).sum()) for k in range(16)]
    drops = [b - a for a, b in zip(values, values[1:])]
    report["hmm likelihood"] = dict(updates=list(range(16)), values=values, smallest_change=min(drops),
                                    passed=bool(min(drops) >= -1e-9 * abs(values[0])))

    # 4. ALS objective along the actual training run
    args, _, _ = make_case("als", "2048", 11, 15)
    ratings, mask, items0, _, reg = args

    def objective(users, items):
        return float((mask * (ratings - users @ items.T) ** 2).sum() + reg * ((users ** 2).sum() + (items ** 2).sum()))
    values = [objective(*als.run(ratings, mask, items0, k, reg)) for k in range(1, 16)]
    rises = [b - a for a, b in zip(values, values[1:])]
    report["als objective"] = dict(sweeps=list(range(1, 16)), values=values, largest_rise=max(rises),
                                   passed=bool(max(rises) <= 1e-9 * values[0]))

    for name, r in report.items():
        print(name, "PASS" if r["passed"] else "FAIL",
              {k: v for k, v in r.items() if k not in ("values", "hand_row", "passed")}, flush=True)
    names = list(report)
    ok = names == EXPECTED["extra_reference_checks"] and all(r["passed"] is True for r in report.values())
    failed = [k for k, r in report.items() if r["passed"] is not True]
    report["summary"] = "all passed" if ok else "some failed or missing"
    report["as_expected"] = ok
    print(report["summary"])
    Path(out).write_text(json.dumps(report, indent=2) + "\n")
    if not ok:
        sys.exit(f"NOT AS EXPECTED: failed {failed}; checks run {names}, expected {EXPECTED['extra_reference_checks']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
