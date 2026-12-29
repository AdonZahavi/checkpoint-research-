import importlib, sys
sys.path.insert(0, "/root/pythia-check/repo/verification")
import new_loops
def still(run, module):
    def again(seed):
        for name in (module, "mlxtend._base._classifier", "mlxtend._base._cluster", "mlxtend._base._iterative_model", "mlxtend._base._base_model"):
            try: m = importlib.import_module(name)
            except ImportError: continue
            if hasattr(m, "time"): m.time = lambda: 1.0
        return run(seed)
    return again
LOOPS = {n: (m, f, l, still(r, m)) for n, (m, f, l, r) in new_loops.LOOPS.items() if "mlxtend" in n}
