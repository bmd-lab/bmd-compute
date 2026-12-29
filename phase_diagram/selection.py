"""Which Materials Project phases join a phase diagram (Lee Burton, Dec 2026; selection policy 2).

1. MP's material IDs are taken exactly as MP returns them: BMD merges no
   phases (no structure matching by BMD).
2. The MP phases that MP's own structure search (mp-api
   ``MPRester.find_structure``) matches to the BMD-relaxed compound are
   dropped in favour of the BMD structure; other polymorphs of that
   composition stay.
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

SELECTION_POLICY_ID = "bmd_compute.phase_diagram_mp_selection"
# Version 2 (Lee Burton, 28 Dec 2026; bmd-policy #18, D-036 (3)(f)): BMD does no
# structure matching of Materials Project phases. Lee: "but its using materials
# project information and tools so why wouldnt it be the materials project
# structure matcher doing the checking?" and "yes go ahead with the MP matching".
# MP's material IDs are used exactly as MP returns them, and the MP phases that
# match the BMD compound are those mp-api's find_structure returns (it runs
# pymatgen's StructureMatcher on our side, configured by mp-api and with
# emmet-core's tolerances, against MP's non-deprecated structures of the same
# reduced formula).
# History: version 1 (v1.11.0, feb3628; not recorded in group records, which are
# read as version 1) merged MP phases of one composition with pymatgen's
# StructureMatcher (pymatgen defaults), kept the lowest of each group with the
# others' IDs as ``merged_ids``, and dropped MP phases BMD's own StructureMatcher
# matched to the BMD compound.
SELECTION_POLICY_VERSION = 2


def selection_record() -> dict:
    """The MP phase selection rule, as recorded in every group."""

    return {
        "policy_id": SELECTION_POLICY_ID,
        "policy_version": SELECTION_POLICY_VERSION,
        "deduplication": "none by BMD: MP's material IDs as MP returns them",
        "target_match": "the MP phases mp-api's MPRester.find_structure(allow_multiple_results=True) "
                        "returns for the BMD compound",
    }


class SelectionError(ValueError):
    """The phase diagram cannot be built from the Materials Project phases."""


@dataclass
class Selection:
    selected: list[Candidate]
    left_out: list[Candidate]
    dropped_as_target: list[Candidate]
    added_by_safeguard: list[str] = field(default_factory=list)
    cutoff_ev_per_atom: float | None = None


def _energy(candidate: Candidate) -> float:
    return float("inf") if candidate.energy_above_hull is None else float(candidate.energy_above_hull)


def rank_key(candidate: Candidate) -> tuple:
    return (_energy(candidate), candidate.nsites, candidate.material_id)


def select_phases(
    elements: tuple[str, ...],
    candidates: list[Candidate],
    *,
    target_structure: Any = None,
    target_match_ids: tuple[str, ...] | list[str] = (),
    limit: int = MAX_MP_PHASES,
) -> Selection:
    """``target_match_ids``: the MP material IDs MP's own structure search matched to the BMD compound
    (``mp_source.fetch_target_matches``); those phases are replaced by it."""

    # bmd-criterion: RC-011
    matched = {str(material_id) for material_id in target_match_ids}
    dropped = [candidate for candidate in candidates if candidate.material_id in matched]
    unique = [candidate for candidate in candidates if candidate.material_id not in matched]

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
    )


__all__ = ["MAX_MP_PHASES", "SELECTION_POLICY_ID", "SELECTION_POLICY_VERSION", "Selection", "SelectionError",
           "rank_key", "select_phases", "selection_record"]
