# Data flow analysis and stuff.
import pathlib
import typing
from copy import deepcopy
from dataclasses import dataclass

from pythia.strategy import iteration_strategy
from pythia.domains import InstructionLattice
from pythia import graph_utils as gu
from pythia import type_system as ts
from pythia import tac
from pythia import disassemble, ast_transform, validate
from checkpoint.fixes import FIXES
from pythia.domains import InvariantMap
from pythia.dom_typed_pointer import (
    TypedPointerLattice,
    find_dirty_roots,
    find_changed,
    find_sharing,
)
from pythia.dom_liveness import LivenessVarLattice

type Cfg = gu.Cfg[tac.Tac]

TYPE_INV_NAME = TypedPointerLattice.name()
LIVENESS_INV_NAME = LivenessVarLattice.name()


@dataclass
class InvariantTriple[Inv]:
    pre: InvariantMap[Inv]
    intermediate: dict[gu.Location, Inv]
    post: InvariantMap[Inv]


def abstract_interpretation[
    Inv
](
    _cfg: Cfg, analysis: InstructionLattice[Inv], keep_intermediate=False
) -> InvariantTriple[Inv]:
    pre_result: InvariantMap[Inv] = {}
    post_result: InvariantMap[Inv] = {}
    intermediate_result: dict[gu.Location, Inv] = {}

    cfg = iteration_strategy(_cfg, analysis.backward)
    wl = [entry] = {cfg.entry_label}
    pre_result[entry] = analysis.initial()
    while wl:
        label = min(wl)
        wl.remove(label)
        block = cfg[label]

        invariant = deepcopy(pre_result[label])
        for i, (index, ins) in enumerate(block.items()):
            location = (label, index)
            if keep_intermediate:
                intermediate_result[location] = deepcopy(invariant)
            try:
                invariant = analysis.transfer(invariant, ins, location)
            except Exception as e:  # pragma: no cover
                e.add_note(f"At {location}")
                e.add_note(f"From {ins}")
                e.add_note(f"Original command: {_cfg.annotator(location, ins)}")
                e.add_note(f"Pre invariant: {invariant}")
                raise e
        post_result[label] = invariant

        for next_label in cfg.successors(label):
            next_pre_invariants = [
                post_result.get(n, analysis.bottom())
                for n in cfg.predecessors(next_label)
            ]
            next_pre = pre_result.get(next_label, analysis.bottom())
            new_next_pre = analysis.join_all(invariant, *next_pre_invariants)
            if not analysis.is_less_than(new_next_pre, next_pre):
                pre_result[next_label] = new_next_pre
                wl.add(next_label)

    pre_result, post_result = cfg.order((pre_result, post_result))
    return InvariantTriple(pre_result, intermediate_result, post_result)


@dataclass
class AnalysisResult:
    cfg: Cfg
    invariants: dict[str, InvariantTriple]
    dirty_map: dict[gu.Location, set[str]]


def print_analysis(
    cfg: Cfg,
    analysis_result: AnalysisResult,
    print_invariants: bool = True,
) -> None:
    dirty_map = {
        gu.find_loop_end(cfg, label): m
        for (label, i), m in analysis_result.dirty_map.items()
    }
    for label, block in sorted(cfg.items()):
        if gu.is_exit(label):
            continue
        if print_invariants:
            print("Pre:")
            for name, invariant_pair in analysis_result.invariants.items():
                pre_invariant = invariant_pair.pre[label]
                print(f"\t{name}: ", end="")
                print(str(pre_invariant))
        gu.print_block(label, block, cfg.annotator)
        if print_invariants:
            print("Post:")
            for name, invariant_pair in analysis_result.invariants.items():
                post_invariant = invariant_pair.post[label]
                print(f"\t{name}:", end="")
                print(str(post_invariant))
            print()
        if (dirty := dirty_map.get(label)) is not None:
            print("Dirty Locals:", ", ".join(dirty))
            print()
        print("Successors:", list(cfg.successors(label)))
        print()


def run(
    cfg: Cfg,
    module_type: ts.Module,
    function_name: str,
    for_locations: frozenset[gu.Location],
) -> AnalysisResult:
    liveness_invariants = abstract_interpretation(
        cfg, LivenessVarLattice(), keep_intermediate=True
    )

    typed_pointer_analysis = TypedPointerLattice(
        liveness_invariants.intermediate, function_name, module_type, for_locations
    )

    typed_pointer_invariants = abstract_interpretation(
        cfg, typed_pointer_analysis, keep_intermediate=False
    )

    typed_pointer_analysis.writes.link_methods(cfg)

    dirty_map = {}
    for loop_start, i in for_locations:
        loc = (loop_start, i)
        loop_entry = original_entry = gu.find_loop_entry(cfg, loop_start)
        if 2 in FIXES and gu.find_loop_ends(cfg, loop_start):
            # Fix 2: find_loop_entry returns the smallest label. In a loop inside another
            # loop that can be the exit.
            loop_entry = gu.find_body_entry(cfg, loop_start)
        loop_end = gu.find_loop_end(cfg, loop_start)
        post_end_invariant = typed_pointer_invariants.post[loop_end]
        pre_start_liveness_invariant = liveness_invariants.pre[loop_entry]
        original = set(
            find_dirty_roots(
                post_end_invariant, liveness_invariants.pre[original_entry]
            )
        )
        ends = [post_end_invariant]
        if 3 in FIXES:
            # Fix 3: find_loop_end returns one block that jumps back to the loop head. A
            # body that ends in if/else, or has a `continue`, has several.
            blocks = gu.find_loop_ends(cfg, loop_start)
            ends = [typed_pointer_invariants.post[b] for b in sorted(blocks)] or ends
        names = {
            name
            for end in ends
            for name in find_dirty_roots(end, pre_start_liveness_invariant)
        }
        # A restored name gets a new object. If a fix saves a name that the original
        # does not, save the names that share its object too, so they stay shared.
        names = names.union(
            *(
                find_sharing(end, pre_start_liveness_invariant, names - original)
                for end in ends
            )
        )
        # Fix 1 repeats the last update from the checkpoint before it. That needs a complete
        # checkpoint: no variable is missing, no slice or view is separated from its object, and
        # the loop changes no input. Otherwise the last update is saved, so that the loop behaves
        # as in the original.
        blocks = sorted(gu.find_loop_ends(cfg, loop_start))
        all_ends = [typed_pointer_invariants.post[b] for b in blocks or [loop_end]]
        body = gu.find_body_entry(cfg, loop_start) if blocks else original_entry
        inside = {loop_start} | gu.find_body(cfg, loop_start)

        def needed(label: gu.Label) -> set[str]:
            live = liveness_invariants.pre[label]
            return {name for end in all_ends for name in find_dirty_roots(end, live)}

        writes = typed_pointer_analysis.writes
        complete = (
            needed(body) <= names
            and not writes.change_input(inside)
            and not any(
                writes.loses_view(inside, end, liveness_invariants.pre[body], names)
                for end in all_ends
            )
        )
        # A loop where fix 2 or 3 adds a variable never behaves as in the original. There,
        # the last save must have all that the code after the loop needs.
        after = [label for label in cfg.successors(loop_start) if label != body]
        enough = names <= original or all(needed(a) <= original for a in after)
        if enough and (not complete or names - original):
            # The last update may be saved (see also links.NotSafe). A restart then goes on
            # after the loop, which can need variables that the body does not.
            names |= original
        added, shared = find_changed(ends, names - original, names & original)
        keep_last = False if not enough else None if complete else True
        dirty_map[loc] = ast_transform.Saved(names, added, shared, keep_last)

    invariants: dict[str, InvariantTriple] = {
        LIVENESS_INV_NAME: liveness_invariants,
        TYPE_INV_NAME: typed_pointer_invariants,
    }
    return AnalysisResult(cfg, invariants, dirty_map)


def analyze_function(
    filename: pathlib.Path,
    function_name: typing.Optional[str],
    print_invariants: bool = False,
    simplify: bool = True,
) -> dict[str, AnalysisResult]:
    parsed_file = disassemble.read_file(filename)
    module_type = ts.parse_file(filename)

    functions = parsed_file.functions
    if function_name is not None:
        functions = {function_name: functions[function_name]}

    analysis_result: dict[str, AnalysisResult] = {}
    for function_name, f in functions.items():
        cfg = tac.make_tac_cfg(f, simplify=simplify)
        validate.validate(cfg, function_name, parsed_file.imports)
        for_annotations = parsed_file.annotated_for[function_name]
        for_locations = gu.find_loops(
            cfg,
            is_loop=lambda ins: (
                isinstance(ins, tac.For) and ins.original_lineno in for_annotations
            ),
        )
        analysis_result[function_name] = run(
            cfg,
            module_type=module_type,
            function_name=function_name,
            for_locations=for_locations,
        )

        if print_invariants:
            print_analysis(cfg, analysis_result[function_name])

    return analysis_result


def analyze_and_transform(
    filename: pathlib.Path,
    function_name: typing.Optional[str],
    print_invariants: bool = False,
    simplify: bool = True,
) -> str:
    analysis_result = analyze_function(
        filename, function_name, print_invariants=print_invariants, simplify=simplify
    )
    dirty_map = {
        function_name: {
            result.cfg[label][i].original_lineno: dirty
            for (label, i), dirty in result.dirty_map.items()
        }
        for function_name, result in analysis_result.items()
    }
    if print_invariants:
        print("Dirty map:\n", dirty_map)
    return ast_transform.transform(filename, dirty_map)
