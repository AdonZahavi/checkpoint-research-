"""The three repairs of this copy of Pythia. All are on by default.

PYTHIA_FIXES switches them for tests: "1,3" turns on fixes 1 and 3, "" turns all of them off, and
then this copy behaves exactly like the original.

1. No save after the last update.
2. For a loop inside another loop, ask what is live at the start of the loop body, not at the exit.
3. Look for changes at every end of the loop body, not only at the last one.
"""

import os

FIXES = frozenset(
    int(n) for n in os.environ.get("PYTHIA_FIXES", "1,2,3").split(",") if n.strip()
)
