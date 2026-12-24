"""The shared list of cases and expected outcomes (tools/expected_cases.json)."""
import json
from pathlib import Path

EXPECTED = json.loads(Path(__file__).with_name("expected_cases.json").read_text())


def modes_of(program):
    """Pythia mode, Locals mode, and the hand-packed mode for the programs that have one."""
    return ["analyze", "naive"] + (["ideal"] if program in EXPECTED["hand_packed"] else [])


def exactly_once(seen, planned, what):
    """A message if the cases that ran are not exactly the planned ones, each once; else None."""
    seen, planned = [tuple(s) for s in seen], [tuple(p) for p in planned]
    if sorted(seen, key=repr) == sorted(planned, key=repr) and len(set(planned)) == len(planned):
        return None
    missing = sorted(set(planned) - set(seen), key=repr)
    extra = sorted(set(seen) - set(planned), key=repr)
    twice = sorted({s for s in seen if seen.count(s) > 1}, key=repr)
    return f"{what}: missing {missing}, not planned {extra}, more than once {twice}"
