"""Make a patched copy of Pythia 7105170's analysis code (the `pythia` package and its type
notes; the checkpoint runtime is not copied and stays the pinned one). The pinned copy in the
image (/opt/pythia) is never changed.

Usage: python apply_fixes.py /opt/pythia /tmp/pythia-fixed
then put /tmp/pythia-fixed before /opt/pythia on PYTHONPATH. The target must not exist yet.

EXPERIMENTAL. This is one possible repair with tests, not a reviewed change to Pythia, and it
is not better than the pinned Pythia everywhere: three small programs in pythia-fixes/tests
(rebind_view, param_alias, unbound_if) are right with the pinned Pythia and wrong with this patch.
See docs/PROPOSED-PYTHIA-FIXES.md.

analysis.py, which names are saved at a marked loop:
  1a. A restored iterator may already be exhausted, so after a save execution continues either at
      the loop body or at the loop exit. Use what is live at every successor of the loop head,
      not only at the body entry.
  1b. Restoring a saved name gives it a new object. A live name that may point to the same
      object as a saved name is therefore saved with it (one pickle keeps their sharing).
  3.  A loop body that ends in a branch has several blocks that jump back to the loop head.
      Join the changes of all of them, not only those of the block with the largest label.
ast_transform.py, the Locals ("naive") rewriter:
  2.  Its `(None,) * n` initialisation is inserted as the second statement, assuming the first is
      a docstring. Insert it first when there is no docstring.
"""
import sys
import shutil
from pathlib import Path

OLD_IMPORT = "from pythia.dom_typed_pointer import TypedPointerLattice, find_dirty_roots\n"
NEW_IMPORT = OLD_IMPORT + "from pythia.dom_typed_pointer import LOCALS, find_reachable\n"

OLD_SELECTION = '''    dirty_map = {}
    for loop_start, i in for_locations:
        loc = (loop_start, i)
        loop_entry = gu.find_loop_entry(cfg, loop_start)
        loop_end = gu.find_loop_end(cfg, loop_start)
        post_end_invariant = typed_pointer_invariants.post[loop_end]
        pre_start_liveness_invariant = liveness_invariants.pre[loop_entry]
        dirty_map[loc] = set(
            find_dirty_roots(post_end_invariant, pre_start_liveness_invariant)
        )
'''

NEW_SELECTION = '''    dirty_map = {}
    dominators = cfg.immediate_dominators()
    for loop_start, i in for_locations:
        loc = (loop_start, i)
        # Fix 1a: live at any successor of the loop head (the body entry and the loop exit).
        # A successor without liveness information raises KeyError instead of being skipped.
        live = None
        for successor in sorted(cfg.successors(loop_start)):
            here = liveness_invariants.pre[successor]
            live = here if live is None else LivenessVarLattice().join(live, here)
        # Fix 3: join the changes of every block that jumps back to the loop head.
        back = sorted(
            p for p in cfg.predecessors(loop_start) if dominated_by(dominators, p, loop_start)
        )
        assert live is not None and back, f"loop at {loop_start}: no successor or no jump back"
        post_end_invariant = typed_pointer_invariants.post[back[0]]
        for p in back[1:]:
            post_end_invariant = typed_pointer_analysis.join(
                post_end_invariant, typed_pointer_invariants.post[p]
            )
        names = set(find_dirty_roots(post_end_invariant, live))
        # Fix 1b: add live names that may share an object with a saved name.
        dirty_map[loc] = names_sharing_objects(post_end_invariant, live, names)
'''

OLD_RUN = "\ndef run(\n"
NEW_RUN = '''
def dominated_by(dominators, label, head) -> bool:
    """True if every path from the function entry to `label` passes through `head`."""
    while label != head:
        parent = dominators.get(label, label)
        if parent == label:
            return False
        label = parent
    return True


def names_sharing_objects(tp, liveness, saved: set[str]) -> set[str]:
    """Fix 1b. `saved` plus every live local that may point to (or reach) an object that a saved
    name also reaches. Restoring only one of two such names would break their sharing."""
    alive = liveness.as_set()
    reach = {}
    for var, target in tp.pointers[LOCALS].items():
        if var.is_stackvar or var.name == "return" or var not in alive:
            continue
        reach[var.name] = set(find_reachable(tp.pointers, alive, set(), target.as_set()))
    saved = set(saved)
    changed = True
    while changed:
        changed = False
        covered = set().union(*(reach.get(name, set()) for name in saved))
        for name, objects in reach.items():
            if name not in saved and objects & covered:
                saved.add(name)
                changed = True
    return saved


def run(
'''

FIXES = {
    "pythia/analysis.py": [
        (OLD_IMPORT, NEW_IMPORT),
        (OLD_SELECTION, NEW_SELECTION),
        (OLD_RUN, NEW_RUN),
    ],
    "pythia/ast_transform.py": [
        ("            res.body.insert(1, initialize)\n",
         "            # Fix 2: keep a real docstring first, otherwise initialise before anything else.\n"
         "            res.body.insert(1 if ast.get_docstring(res) is not None else 0, initialize)\n"),
    ],
}


def main(source, target):
    source, target = Path(source), Path(target)
    if target.exists():
        sys.exit(f"{target} already exists: choose a new folder (nothing is deleted or overwritten)")
    for part in ("pythia", "typeshed_mini"):
        shutil.copytree(source / part, target / part)
    for name, replacements in FIXES.items():
        path = target / name
        text = path.read_text()
        for old, new in replacements:
            assert text.count(old) == 1, f"{name}: the text to patch was not found exactly once:\n{old}"
            text = text.replace(old, new)
        path.write_text(text)
    print("patched copy at", target)


if __name__ == "__main__":
    main(*sys.argv[1:])
