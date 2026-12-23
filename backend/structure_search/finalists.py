"""Final energies of structures found by a USPEX search: the ordinary BMD Compute calculation.

A structure's origin must not change the methodology of its final energy. A
finalist of a search is therefore not given a search-specific "final" step:
it is planned exactly as any structure submitted to BMD Compute is, through
the ordinary calculation path (``main.plan_calculation_request``, the
machine API's entry into BMD's scientific resolution), with the Desired
Output :data:`FINAL_EVALUATION_DESIRED_OUTPUT`. Every automatic treatment
BMD applies to the structure (spin polarisation, DFT+U, SOC, DFT-D3, POTCARs,
cutoffs, convergence settings) comes from that path, so compatibility with a
known structure calculated directly is by construction, not by keeping two
implementations in step.

This module only turns a USPEX individual into that ordinary request and
records where the structure came from. The search's own energies remain
search-grade fitness values; they are carried in ``origin`` for traceability
and are never a final energy.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

FINAL_EVALUATION_DESIRED_OUTPUT = "relaxed_energy"
FINAL_EVALUATION_PLANNER = "main.plan_calculation_request"
ORIGIN_SCHEMA = "bmd_compute.structure_search_finalist_origin"
ORIGIN_SCHEMA_VERSION = 1


def final_evaluation_record() -> dict[str, Any]:
    """How a finalist's final energy is obtained (recorded in every search plan)."""

    return {
        "method": (
            "the ordinary BMD Compute calculation of each finalist structure: Desired Output "
            f"{FINAL_EVALUATION_DESIRED_OUTPUT} (BMD adaptive geometry relaxation, then a static energy), "
            "with every automatic treatment BMD applies to that structure"
        ),
        "desired_output": FINAL_EVALUATION_DESIRED_OUTPUT,
        "planned_by": f"{FINAL_EVALUATION_PLANNER} (the ordinary calculation path; no search-specific settings)",
        "protocols": ["bmd_compute.geometry_relaxation/1", "bmd_compute.geometry_convergence/1"],
        "search_energies": "search-grade fitness only; never reported as final energies",
    }


def structure_text(structure) -> str:
    """The finalist as POSCAR text, as a user would submit it (species line included)."""

    from pymatgen.io.vasp import Poscar

    return Poscar(structure).get_str()


def final_evaluation_request(
    structure,
    *,
    plan_digest: str,
    individual_id: int,
    search_energy_ev: float | None = None,
) -> dict[str, Any]:
    """The ordinary BMD Compute request for one finalist, and its origin.

    ``request`` holds exactly the arguments an ordinary calculation of the
    structure takes (``structure_text``, ``fmt``, ``desired_output``), so
    ``main.plan_calculation_request(**request)`` plans it as it plans any
    structure. ``origin`` links it to the search (plan digest, individual,
    structure SHA-256) and labels the search energy as search-grade.
    """

    text = structure_text(structure)
    return {
        "request": {"structure_text": text, "fmt": "poscar", "desired_output": FINAL_EVALUATION_DESIRED_OUTPUT},
        "origin": {
            "schema": ORIGIN_SCHEMA,
            "schema_version": ORIGIN_SCHEMA_VERSION,
            "kind": "uspex_structure_search",
            "search_plan_digest": plan_digest,
            "individual_id": int(individual_id),
            "structure_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "search_energy_ev": search_energy_ev,
            "search_energy_grade": "search-grade fitness, not a final energy",
        },
    }


def final_evaluation_requests(
    calculation_dir: str,
    plan_digest: str,
    individual_ids,
    *,
    energies: Mapping[int, float] | None = None,
    results_folder: str | None = None,
) -> list[dict[str, Any]]:
    """:func:`final_evaluation_request` for chosen individuals of a finished search."""

    from backend.structure_search.results import load_structures

    structures = load_structures(calculation_dir, list(individual_ids), results_folder=results_folder)
    return [
        final_evaluation_request(
            structures[individual], plan_digest=plan_digest, individual_id=individual,
            search_energy_ev=(energies or {}).get(individual),
        )
        for individual in individual_ids
    ]


__all__ = [
    "FINAL_EVALUATION_DESIRED_OUTPUT",
    "FINAL_EVALUATION_PLANNER",
    "final_evaluation_record",
    "final_evaluation_request",
    "final_evaluation_requests",
    "structure_text",
]
