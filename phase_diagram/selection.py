"""Which Materials Project phases join a phase diagram (Lee Burton, Dec 2026).

1. Duplicates are removed with ``StructureMatcher`` (pymatgen defaults) within
   each composition; of a matching group, the phase with the smallest MP
   energy above hull is kept (ties: fewer atoms, then MP ID) and the others'
   IDs are recorded with it.
2. An MP phase matching the BMD-relaxed compound is dropped in favour of the
   BMD structure; other polymorphs of that composition stay.
3. Every element of the system must have at least one experimental phase;
   otherwise the diagram stops (no substitution).
4. The remaining candidates are ranked by MP's own ``energy_above_hull``,
   smallest first (ties: fewer atoms per cell, then MP ID), and up to
   ``MAX_MP_PHASES`` are taken. Stable phases (0) come first, so the element
   references come in naturally.
5. Safeguard: if the cut would leave an element with no phase at all (only
   possible with more than 30 stable phases), that element's lowest phase is
   added anyway, since a hull needs every element's reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from phase_diagram.mp_source import Candidate

MAX_MP_PHASES = 30


class SelectionError(ValueError):
    """The phase diagram cannot be built from the Materials Project phases."""


@dataclass
class Selection:
    selected: list[Candidate]
    left_out: list[Candidate]
    dropped_as_target: list[Candidate]
    added_by_safeguard: list[str] = field(default_factory=list)
    cutoff_ev_per_atom: float | None = None
    candidates_after_dedup: int = 0


def _energy(candidate: Candidate) -> float:
    return float("inf") if candidate.energy_above_hull is None else float(candidate.energy_above_hull)


def rank_key(candidate: Candidate) -> tuple:
    return (_energy(candidate), candidate.nsites, candidate.material_id)


def _matcher():
    from pymatgen.analysis.structure_matcher import StructureMatcher

    return StructureMatcher()


def deduplicate(candidates: list[Candidate]) -> list[Candidate]:
    matcher = _matcher()
    by_composition: dict[str, list[Candidate]] = {}
    for candidate in sorted(candidates, key=rank_key):
        by_composition.setdefault(candidate.composition_key, []).append(candidate)
    kept: list[Candidate] = []
    for group in by_composition.values():
        representatives: list[Candidate] = []
        for candidate in group:  # already in rank order: the first of a match group is kept
            match = next(
                (rep for rep in representatives if matcher.fit(rep.structure, candidate.structure)),
                None,
            )
            if match is None:
                representatives.append(candidate)
            else:
                match.merged_ids.append(candidate.material_id)
        kept.extend(representatives)
    return sorted(kept, key=rank_key)


def select_phases(
    elements: tuple[str, ...],
    candidates: list[Candidate],
    *,
    target_structure: Any = None,
    limit: int = MAX_MP_PHASES,
) -> Selection:
    unique = deduplicate(candidates)

    dropped: list[Candidate] = []
    if target_structure is not None:
        matcher = _matcher()
        target_formula = target_structure.composition.reduced_formula
        remaining = []
        for candidate in unique:
            if candidate.composition_key == target_formula and matcher.fit(target_structure, candidate.structure):
                dropped.append(candidate)
            else:
                remaining.append(candidate)
        unique = remaining

    references = {candidate.elements[0] for candidate in unique if len(candidate.elements) == 1}
    if target_structure is not None and len(target_structure.composition.elements) == 1:
        references.add(target_structure.composition.elements[0].symbol)
    missing = [element for element in sorted(elements) if element not in references]
    if missing:
        raise SelectionError(
            "The Materials Project has no experimentally reported phase of "
            + ", ".join(missing)
            + ", so this phase diagram cannot be built. Nothing was submitted."
        )

    ranked = sorted(unique, key=rank_key)
    selected = ranked[:limit]
    left_out = ranked[limit:]
    added: list[str] = []
    present = {candidate.elements[0] for candidate in selected if len(candidate.elements) == 1}
    if target_structure is not None and len(target_structure.composition.elements) == 1:
        present.add(target_structure.composition.elements[0].symbol)
    for element in sorted(elements):
        if element in present:
            continue
        lowest = next(
            candidate for candidate in left_out if candidate.elements == (element,)
        )
        selected.append(lowest)
        left_out.remove(lowest)
        added.append(element)
    cutoff = _energy(ranked[limit - 1]) if len(ranked) > limit else None
    return Selection(
        selected=selected,
        left_out=left_out,
        dropped_as_target=dropped,
        added_by_safeguard=added,
        cutoff_ev_per_atom=cutoff,
        candidates_after_dedup=len(ranked),
    )


__all__ = ["MAX_MP_PHASES", "Selection", "SelectionError", "deduplicate", "rank_key", "select_phases"]
