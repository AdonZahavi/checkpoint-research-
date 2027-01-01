import sys, importlib
sys.path.insert(0, "/tmp/h1")
LOOPS = {}
for n in sorted(p.stem for p in __import__('pathlib').Path('/tmp/h1').glob('*.py') if p.stem != 'loops'):
    src = open(f"/tmp/h1/{n}.py").read().split("\n")
    line = next(k for k, l in enumerate(src, 1) if "# type: int" in l)
    def run(seed, n=n):
        m = importlib.import_module(n); return m.run(*m.args())
    LOOPS[n] = (n, "run", line, run)
