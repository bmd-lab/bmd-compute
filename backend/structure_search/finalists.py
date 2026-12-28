"""Finalists of a USPEX search: their selection and their final energies.

A structure's origin must not change the methodology of its final energy. A
finalist of a search is therefore not given a search-specific "final" step:
it is planned exactly as any structure submitted to BMD Compute is, through
the ordinary calculation path (``main.plan_calculation_request``, the
machine API's entry into BMD's scientific resolution), with the Desired
Output :data:`FINAL_EVALUATION_DESIRED_OUTPUT`, the phase-diagram static
(``backend.calculations.phase_diagram_recipe``): BMD's ordinary Static Energy
resolution (spin polarisation, DFT+U, SOC, POTCARs, cutoffs, the static
k-point rule) with every dispersion correction removed and the plan refused
if one remains (lab decision, 19 Dec 2026: no DFT-D3 in the final static).
Compatibility with a known structure calculated directly, and with the
phase diagram, is by construction, not by keeping two implementations in
step.

The finalist's geometry is the search's own: USPEX relaxed it through the
search ladder at BMD geometry settings, and the ranking step (INCAR policy
v4) is a BMD Static Energy at the static k-point standard. The final energy
is therefore a BMD Static Energy of that structure without DFT-D3 (Desired
Output ``phase_diagram_static``), with every other treatment BMD applies, SOC
included; no extra relaxation (lab decision, Lee Burton, 16 Dec 2026, superseding the
Relaxed Energy part of 9 Dec 2026).

This module selects the finalists (:func:`select_finalists`, every distinct
structure within :data:`ENERGY_MARGIN_MEV_PER_ATOM` of the lowest), turns a
USPEX individual into the ordinary request and records where the structure
came from. The search's own energies remain
search-grade fitness values; they are carried in ``origin`` for traceability
and are never a final energy.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping

FINAL_EVALUATION_DESIRED_OUTPUT = "phase_diagram_static"
FINAL_EVALUATION_PLANNER = "main.plan_calculation_request"
ORIGIN_SCHEMA = "bmd_compute.structure_search_finalist_origin"
ORIGIN_SCHEMA_VERSION = 1


def final_evaluation_record() -> dict[str, Any]:
    """How a finalist's final energy is obtained (recorded in every search plan)."""

    return {
        "method": (
            "the ordinary BMD Compute calculation of each finalist structure: Desired Output "
            f"{FINAL_EVALUATION_DESIRED_OUTPUT} (the BMD Static Energy at the search's relaxed geometry, "
            "without DFT-D3; no further relaxation), with every other automatic treatment BMD applies to that "
            "structure, SOC included"
        ),
        "desired_output": FINAL_EVALUATION_DESIRED_OUTPUT,
        "planned_by": f"{FINAL_EVALUATION_PLANNER} (the ordinary calculation path; no search-specific settings)",
        # Recipe policy 2: the r2SCAN standard's static (v1.11.0: bmd_compute.static_kpoints/1, a PBE static).
        "protocols": ["bmd_compute.r2scan_standard/1", "bmd_compute.phase_diagram_static/2"],
        "geometry": "the search's relaxed structure (INCAR policy 6: step 4, MP24's r2SCAN relaxation)",
        "search_energies": "search-grade fitness only; never reported as final energies",
        "geometry_dispersion": (
            "INCAR policy 6: no step carries DFT-D3 (r2SCAN standard spec section 4.2). Searches of INCAR "
            "policy 5 ran the last relaxation (step 4) of 0D/2D candidates with DFT-D3(BJ); a finalist's "
            "origin records that decision (step4_dispersion) when it is passed"
        ),
        "soc_start_moments": {
            "rule": "SOC statics start from pymatgen's default moments (method considerations v8) and VASP "
                    "evolves them; each finalist SOC static is checked for the moments collapsing to about zero",
            "check": SOC_MOMENT_CHECK_ID,
            "check_version": SOC_MOMENT_CHECK_VERSION,
            "applied_by": "finalists.soc_moment_check_from_run on the finalist's finished static",
        },
        "final_static_dispersion": {
            "rule": "the final static carries no DFT-D3 (lab decision, 19 Dec 2026): finalists are r2SCAN single "
                    "points (the BMD standard static, recipe policy 2, r2SCAN spec section 3) on the search's "
                    "geometries, which come from MP24's r2SCAN relaxation (INCAR policy 6; policy 5 searches: "
                    "the PBE ladder, PBE-D3 for 0D/2D)",
            "status": "applied",
            "recipe": "phase_diagram_static (bmd_compute.phase_diagram_static/2, MP24StaticMaker): every dispersion "
                      "treatment removed, the plan refused if one remains; no +U; SOC and the other treatments as "
                      "BMD applies them",
        },
        "lab_decision": {
            "topic": "Finalist final energy",
            "date": "2026-12-16",
            "decided_by": "Lee Burton",
            "rule": "a finalist's final energy is the ordinary BMD Static Energy (with SOC where BMD applies it) "
                    "of the search's relaxed structure, with no extra relaxation; this supersedes the "
                    "Relaxed Energy part of the 9 Dec 2026 decision",
        },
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
    step4_dispersion: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The ordinary BMD Compute request for one finalist, and its origin.

    ``request`` holds exactly the arguments an ordinary calculation of the
    structure takes (``structure_text``, ``fmt``, ``desired_output``), so
    ``main.plan_calculation_request(**request)`` plans it as it plans any
    structure. ``origin`` links it to the search (plan digest, individual,
    structure SHA-256) and labels the search energy as search-grade.
    ``step4_dispersion`` is the launcher's ``dispersion_decision`` for the
    candidate's last relaxation of a search of INCAR policy v5, when known:
    the origin then says whether the geometry is PBE-D3-relaxed (0D/2D) or
    PBE-relaxed. INCAR policy 6 writes no such decision (no step carries
    DFT-D3).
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
            **({"step4_dispersion": dict(step4_dispersion),
                "geometry": "PBE-D3-relaxed (0D/2D)" if step4_dispersion.get("applied") else "PBE-relaxed"}
               if step4_dispersion is not None else {}),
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


# ---------------------------------------------------------------------------
# Finalist selection (policy bmd_compute.structure_search_finalist_selection v1)
# ---------------------------------------------------------------------------

SELECTION_POLICY_ID = "bmd_compute.structure_search_finalist_selection"
SELECTION_POLICY_VERSION = 1
# Every distinct structure within this margin of the lowest search energy per
# atom is a finalist; there is no fixed count (lab decision D2, Lee Burton,
# 16 Dec 2026). The ranking energies (INCAR policy v4, the BMD Static
# standard) agree to about 0.5 meV/atom across cell shapes, and drift strain
# in a search geometry only raises a candidate's energy, by up to a few
# meV/atom (+4.6 for the Au pilot's sheared family).
ENERGY_MARGIN_MEV_PER_ATOM = 5.0
# More finalists than this are recorded with a warning, never truncated.
WARN_ABOVE_COUNT = 10
# pymatgen StructureMatcher tolerances for "the same structure". Tighter than
# pymatgen's defaults (0.2 / 0.3 / 5), so distinct structures are not merged:
# a duplicate costs one extra static, a wrong merge could drop the answer.
# On the 17 structures of the Au pilot (attempt 4efaa264) they give the six
# strained-fcc copies one group, {g1_n08, g1_n04, g2_n17, g1_n03} one group,
# and g1_n06, g2_n11 and g1_n09 their own (tests/test_structure_search_finalist_selection.py).
MATCHER_TOLERANCES: Mapping[str, float] = {"ltol": 0.1, "stol": 0.2, "angle_tol": 3.0}
_MARGIN_TOLERANCE_EV = 1e-9


def selection_record() -> dict[str, Any]:
    """The finalist selection rule, as recorded in every search plan."""

    return {
        "policy_id": SELECTION_POLICY_ID,
        "policy_version": SELECTION_POLICY_VERSION,
        "rule": (
            "every structurally distinct candidate whose search energy per atom (ranking step, "
            f"the BMD Static standard) is within {ENERGY_MARGIN_MEV_PER_ATOM} meV/atom of the lowest; "
            "no fixed count"
        ),
        "energy_margin_mev_per_atom": ENERGY_MARGIN_MEV_PER_ATOM,
        "deduplication": {
            "method": "pymatgen StructureMatcher (primitive cells, volume scaled)",
            "tolerances": dict(MATCHER_TOLERANCES),
            "representative": "the group's lowest search energy per atom",
        },
        "warn_above_count": WARN_ABOVE_COUNT,
        "truncation": "never",
        "lab_decision": {
            "topic": "Finalist selection",
            "date": "2026-12-16",
            "decided_by": "Lee Burton",
            "rule": "every distinct structure within 5 meV/atom of the lowest is a finalist (no fixed count); "
                    "this replaces the five-lowest count of 6 Nov 2026",
        },
    }


def select_finalists(candidates, structures: Mapping[Any, Any]) -> dict[str, Any]:
    """Choose the finalists of a search (:func:`selection_record`).

    ``candidates`` are rows with ``key`` (any hashable identifier, such as
    ``(results_folder, id)``) and ``energy_ev_per_atom``; ``structures``
    maps each key within the margin to its structure. Candidates without an
    energy are ignored. Returns the finalists (one per structure group,
    lowest energy first) with every group member, relative energies in
    meV/atom and any warning.
    """

    from pymatgen.analysis.structure_matcher import StructureMatcher

    scored = sorted(
        (row for row in candidates if row.get("energy_ev_per_atom") is not None),
        key=lambda row: float(row["energy_ev_per_atom"]),
    )
    if not scored:
        return {**_selection_header(), "lowest_energy_ev_per_atom": None, "finalists": [],
                "warnings": ["No candidate has an energy; nothing to select."]}
    lowest = float(scored[0]["energy_ev_per_atom"])
    margin_ev = ENERGY_MARGIN_MEV_PER_ATOM / 1000.0
    within = [row for row in scored if float(row["energy_ev_per_atom"]) - lowest <= margin_ev + _MARGIN_TOLERANCE_EV]
    missing = [row["key"] for row in within if row["key"] not in structures]
    if missing:
        raise ValueError(f"No structure for candidate(s) within the margin: {missing}")

    matcher = StructureMatcher(**MATCHER_TOLERANCES)
    groups: list[list[Mapping[str, Any]]] = []
    for row in within:  # lowest energy first, so each group's first member is its representative
        for group in groups:
            if matcher.fit(structures[group[0]["key"]], structures[row["key"]]):
                group.append(row)
                break
        else:
            groups.append([row])

    def relative(row) -> float:
        return round((float(row["energy_ev_per_atom"]) - lowest) * 1000.0, 3)

    finalists = [
        {
            "key": group[0]["key"],
            "energy_ev_per_atom": float(group[0]["energy_ev_per_atom"]),
            "relative_mev_per_atom": relative(group[0]),
            "members": [{"key": row["key"], "relative_mev_per_atom": relative(row)} for row in group],
        }
        for group in groups
    ]
    warnings = []
    if len(finalists) > WARN_ABOVE_COUNT:
        warnings.append(
            f"{len(finalists)} distinct structures lie within {ENERGY_MARGIN_MEV_PER_ATOM} meV/atom of the "
            f"lowest (more than {WARN_ABOVE_COUNT}); all are finalists."
        )
    return {
        **_selection_header(),
        "lowest_energy_ev_per_atom": lowest,
        "candidates_within_margin": len(within),
        "finalists": finalists,
        "warnings": warnings,
    }


def _selection_header() -> dict[str, Any]:
    return {
        "policy_id": SELECTION_POLICY_ID,
        "policy_version": SELECTION_POLICY_VERSION,
        "energy_margin_mev_per_atom": ENERGY_MARGIN_MEV_PER_ATOM,
        "matcher_tolerances": dict(MATCHER_TOLERANCES),
    }


def select_finalists_from_search(calculation_dir: str) -> dict[str, Any]:
    """:func:`select_finalists` for a finished USPEX search directory.

    Candidates are :func:`backend.structure_search.results.summarise_search`'s
    ranked candidates (each kept-best lineage once, energies from the ranking
    step); keys are ``(results_folder, id)``.
    """

    from backend.structure_search.results import load_structures, summarise_search

    summary = summarise_search(calculation_dir, max_candidates=10**9)
    rows = [
        {"key": (row["results_folder"], int(row["id"])), "energy_ev_per_atom": row["energy_ev_per_atom"]}
        for row in summary["candidates"]
        if row.get("energy_ev_per_atom") is not None
    ]
    if not rows:
        return select_finalists([], {})
    lowest = min(float(row["energy_ev_per_atom"]) for row in rows)
    margin_ev = ENERGY_MARGIN_MEV_PER_ATOM / 1000.0
    needed: dict[str, list[int]] = {}
    for row in rows:
        if float(row["energy_ev_per_atom"]) - lowest <= margin_ev + _MARGIN_TOLERANCE_EV:
            folder, individual = row["key"]
            needed.setdefault(folder, []).append(individual)
    structures: dict[Any, Any] = {}
    for folder, ids in needed.items():
        for individual, structure in load_structures(calculation_dir, ids, results_folder=folder).items():
            structures[(folder, individual)] = structure
    selection = select_finalists(rows, structures)
    selection["warnings"] = list(summary.get("warnings", [])) + selection["warnings"]
    return selection


# ---------------------------------------------------------------------------
# SOC start moments of a finalist's final static (method considerations v8)
# ---------------------------------------------------------------------------

SOC_MOMENT_CHECK_ID = "bmd_compute.structure_search_finalist_soc_moments"
SOC_MOMENT_CHECK_VERSION = 1
# Provisional thresholds (lab review pending): a moment this small is the
# numerical remainder of the 0.6 uB starts, not magnetism.
SOC_MOMENT_TOTAL_TOLERANCE_MUB_PER_ATOM = 0.01
SOC_MOMENT_SITE_TOLERANCE_MUB = 0.05

_FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"


def _final_total_moment(oszicar_text: str) -> list[float] | None:
    import re

    found = None
    for line in oszicar_text.splitlines():
        if " F=" in line and "mag=" in line:
            found = [float(x.replace("D", "E").replace("d", "e"))
                     for x in re.findall(_FLOAT, line.split("mag=", 1)[1])]
    return found


def _final_site_moments(outcar_text: str) -> list[list[float]] | None:
    """Per-site moments of the last ``magnetization (x|y|z)`` blocks (one component per block)."""

    import re

    components: dict[str, list[float]] = {}
    lines = outcar_text.splitlines()
    for index, line in enumerate(lines):
        match = re.match(r"\s*magnetization \(([xyz])\)", line)
        if not match:
            continue
        values = []
        for row in lines[index + 1:]:
            words = row.split()
            if words and words[0].isdigit() and len(words) >= 2:
                values.append(float(words[-1]))
            elif words and words[0] == "tot":
                break
        components[match.group(1)] = values
    if not components:
        return None
    axes = [axis for axis in "xyz" if axis in components]
    return [list(site) for site in zip(*(components[axis] for axis in axes))]


def _start_magmom(text: str | None) -> list[float] | None:
    """The ``MAGMOM`` a run started from, from its INCAR or OUTCAR's INCAR echo (``n*value`` expanded)."""

    import re

    for line in (text or "").splitlines():
        match = re.match(r"\s*MAGMOM\s*=\s*([^#!]*)", line)
        if match:
            values: list[float] = []
            for word in match.group(1).split():
                count, _, value = word.rpartition("*")
                values.extend([float(value)] * (int(count) if count else 1))
            return values
    return None


def soc_moment_check(oszicar_text: str, outcar_text: str | None, *, natoms: int,
                     incar_text: str | None = None) -> dict[str, Any]:
    """Whether a finalist's SOC static ended with its start moments collapsed to about zero.

    Under method considerations v8 an automatic SOC static starts from
    pymatgen's default moments (0.6 uB for elements without a listed value,
    e.g. Au) and VASP lets them evolve. For a non-magnetic finalist they
    should collapse to about zero; a remaining moment is either real
    magnetism or a spurious SCF solution, and is flagged for review, never
    silently accepted. The record keeps the final total moment (OSZICAR) and
    the largest site moment (OUTCAR). Evidence only: the energy is not
    changed or rejected here. ``start_moments`` is the ``MAGMOM`` the run
    actually started from (INCAR, else OUTCAR's echo), not the policy.
    """

    total = _final_total_moment(oszicar_text)
    sites = _final_site_moments(outcar_text) if outcar_text else None
    if total is None:
        return {"check": SOC_MOMENT_CHECK_ID, "version": SOC_MOMENT_CHECK_VERSION, "status": "not_assessed",
                "reason": "no final 'mag=' entry in OSZICAR"}
    total_abs = math.sqrt(sum(x * x for x in total))
    site_max = None if sites is None else max((math.sqrt(sum(x * x for x in site)) for site in sites), default=0.0)
    collapsed = (total_abs / max(int(natoms), 1) <= SOC_MOMENT_TOTAL_TOLERANCE_MUB_PER_ATOM
                 and (site_max is None or site_max <= SOC_MOMENT_SITE_TOLERANCE_MUB))
    return {
        "check": SOC_MOMENT_CHECK_ID,
        "version": SOC_MOMENT_CHECK_VERSION,
        "status": "collapsed" if collapsed else "moment_remains_review",
        "final_total_moment_mub": total,
        "final_total_moment_abs_mub_per_atom": total_abs / max(int(natoms), 1),
        "max_site_moment_mub": site_max,
        "tolerances": {"total_mub_per_atom": SOC_MOMENT_TOTAL_TOLERANCE_MUB_PER_ATOM,
                       "site_mub": SOC_MOMENT_SITE_TOLERANCE_MUB, "status": "provisional"},
        "start_moments": _start_moments_record(incar_text, outcar_text),
    }


def _start_moments_record(incar_text: str | None, outcar_text: str | None) -> dict[str, Any]:
    for source, text in (("INCAR", incar_text), ("OUTCAR", outcar_text)):
        magmom = _start_magmom(text)
        if magmom is not None:
            return {"source": source, "magmom": magmom}
    return {"source": None, "magmom": None, "status": "not_recorded"}


def soc_moment_check_from_run(run_dir: str, *, natoms: int) -> dict[str, Any]:
    """:func:`soc_moment_check` on a finished static's ``OSZICAR`` and ``OUTCAR``."""

    from pathlib import Path

    root = Path(run_dir)
    oszicar = (root / "OSZICAR").read_text(encoding="utf-8", errors="replace")
    outcar_path = root / "OUTCAR"
    outcar = outcar_path.read_text(encoding="utf-8", errors="replace") if outcar_path.exists() else None
    incar_path = root / "INCAR"
    incar = incar_path.read_text(encoding="utf-8", errors="replace") if incar_path.exists() else None
    return soc_moment_check(oszicar, outcar, natoms=natoms, incar_text=incar)


__all__ = [
    "ENERGY_MARGIN_MEV_PER_ATOM",
    "FINAL_EVALUATION_DESIRED_OUTPUT",
    "FINAL_EVALUATION_PLANNER",
    "MATCHER_TOLERANCES",
    "SELECTION_POLICY_ID",
    "SELECTION_POLICY_VERSION",
    "WARN_ABOVE_COUNT",
    "final_evaluation_record",
    "final_evaluation_request",
    "final_evaluation_requests",
    "select_finalists",
    "select_finalists_from_search",
    "selection_record",
    "soc_moment_check",
    "soc_moment_check_from_run",
    "structure_text",
]
