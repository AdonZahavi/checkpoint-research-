"""Check all audit rows, helper effects and one-step equivalence. Backfill replay traces if needed."""
import contextlib
import json
import tempfile
from pathlib import Path
import numpy as np
from style_audit import LAB, OUT, SIZES, SEEDS, STEPS, check, inputs, instrument, load_kernel, restart, variants, write_json


def fresh(function, *args):
    arrays = [a for a in args if isinstance(a, np.ndarray)]
    prior = [a.copy() for a in arrays]
    result = function(*args)
    second = function(*args)
    first_arrays = list(result) if isinstance(result, tuple) else [result]
    second_arrays = list(second) if isinstance(second, tuple) else [second]
    for i, (value, other) in enumerate(zip(first_arrays, second_arrays, strict=True)):
        np.testing.assert_array_equal(value, other, strict=True)
        assert all(not np.shares_memory(value, a) for a in arrays+second_arrays+first_arrays[:i])
    for a, original in zip(arrays, prior):
        np.testing.assert_array_equal(a, original, strict=True)
    return result


def main():
    path = OUT/"style-audit.json"
    report = json.loads(path.read_text())
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        root = Path(tmp)
        for model, steps in STEPS.items():
            args = inputs(model,SIZES[0],SEEDS[0],steps)
            one = inputs(model,SIZES[0],SEEDS[0],1)
            for style, src, state in variants(model):
                paths, generated = instrument(root / f"{model}-{style}", src, state)
                entry = report["models"][model][style]
                for key in ("source_sha256","fields","generation_errors","identical_auto_manual_source"):
                    assert entry[key] == generated[key], (model,style,key)
                if style == "named":
                    reference = load_kernel(paths["original"])
                if style != "tuple_step":
                    assert "analyze" in paths and generated["identical_auto_manual_source"], (model,style,generated)
                for mode, fields in generated["fields"].items():
                    if mode in ("manual","analyze"):
                        assert sorted(fields) == sorted(state)
                packed = style == "packed_step"
                for mode, file in paths.items():
                    check(load_kernel(file)(*one),reference(*one),packed)
                env = load_kernel(paths["original"]).__globals__
                if model in ("mlp","gmm") and style in ("tuple_step","packed_step"):
                    if model == "mlp":
                        x,y,w1,w2,_,rate = args
                        base = [x,y,rate]
                        params = [w1,w2,np.zeros(w1.shape[1]),np.zeros(1)]
                    else:
                        x,w,mu,var,_ = args
                        base, params = [x], [w,mu,var]
                    if packed:
                        params = [fresh(env["pack"],*params)]
                    fresh(env["packed_step" if packed else "one_step"],*base,*params)
                if style == "exposed_bootstrap":
                    x,y,seeds,_,depth = args
                    counts = fresh(env["bootstrap"],y,seeds,0)
                    fresh(env["fit_weighted"],x,y,seeds,0,depth,counts)
                if any("resumed_steps" not in rec for rec in entry["recovery"]):
                    entry["recovery"] = restart(paths,args,steps,reference(*args),packed,root)
                for rec in entry["recovery"]:
                    stop = rec["durable_updates"]
                    assert rec["interrupted_steps"] == list(range(stop+1))
                    assert rec["resumed_steps"] == list(range(stop, steps))
                entry["train_rows"] = {size:len(inputs(model,size,SEEDS[0],steps)[0]) for size in SIZES}
                entry["one_update_checked"] = True
                entry["new_helper_contracts_checked"] = style in ("tuple_step","packed_step","exposed_bootstrap")
                print(model,style,"verified",flush=True)
    write_json(path,report)


if __name__ == "__main__":
    main()
