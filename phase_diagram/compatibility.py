"""Which phase-diagram statics may share one convex hull.

The BMD hull combines raw energies with no correction scheme. Energies are only
comparable when they were made the same way, so every static must pass the
per-run checks below, and the statics on one hull must then agree element by
element on POTCAR.

Per-run requirements (a missing value is a mismatch, never a match), recipe
policy 2 (BMD standard 3, r2SCAN spec section 5):

- recipe: the phase-diagram static, policy ``REQUIRED_RECIPE`` (one
  spin-polarised r2SCAN static, ``MP24StaticMaker``, no dispersion correction).
  A policy-1 static (v1.11.0: PBE) is excluded as an earlier BMD standard and is
  never reused on this hull;
- functional: r2SCAN (``METAGGA = R2SCAN``, ``GGA`` unset or ``--``, no
  ``LHFCALC``);
- no +U: any ``LDAU = True`` excludes the run ("r2SCAN standard runs carry no
  +U"). No valid run can differ in +U, so the hull-wide +U comparison of
  v1.11.0 (Lee Burton, 26 Dec 2026, r2SCAN spec section 9.1) is gone;
- no dispersion: no ``IVDW`` in the static's parameters;
- spin-polarised: ``ISPIN = 2``, or noncollinear (SOC statics run
  ``vasp_ncl``, where the plan's non-zero vector starting moments carry the
  spin polarisation);
- finished: the static's vasprun.xml is complete and electronically
  converged;
- POTCAR set: ``REQUIRED_POTCAR_FUNCTIONAL``;
- k-points: MP24's rule for a static with no previous job, ``KSPACING``
  ``REQUIRED_KSPACING`` in the static's own INCAR and no KPOINTS file
  (v1.11.0: BMD's static k-point rule, a Gamma-centred KPOINTS at 0.020 1/A).

- POTCAR per element: the BMD standard's, MP24's table
  (``backend.structure_search.potcar.bmd_potcar_symbol``); a run using another
  POTCAR for one of its elements is excluded and listed with "POTCAR X for El,
  the standard is Y". A POTCAR that cannot be read is a per-run reason, never a
  match.

Every run is judged on its own, so runs on the hull always share one POTCAR per
element. History: up to v1.11.0 (feb3628) runs that disagreed on an element's
POTCAR were not judged against the table; instead **no hull was built**
(``treatment_conflicts``, status ``mixed_treatments``). Item 7 and Q7 (Lee
Burton, 28 Dec 2026) replaced that with this per-run reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from backend.calculations.phase_diagram_recipe import POLICY as REQUIRED_RECIPE
from backend.calculations.phase_diagram_recipe import POLICY_ID
from backend.structure_search.potcar import bmd_potcar_symbol
from phase_diagram.planning import REQUIRED_KSPACING

REQUIRED_POTCAR_FUNCTIONAL = "PBE_64"
EARLIER_STANDARD_RECIPES = frozenset({f"{POLICY_ID}/1"})

_KSPACING_TOLERANCE = 1e-6

REASON_RECIPE = "not a phase-diagram static of the current recipe policy"
REASON_DISPERSION = "the static used a dispersion correction (IVDW)"
REASON_SPIN = "the static was not spin-polarised (neither ISPIN = 2 nor noncollinear)"
REASON_UNFINISHED = "final static did not finish"
REASON_SCF = "final static is not electronically converged"
REASON_FUNCTIONAL = "functional is not r2SCAN (earlier BMD standard)"
REASON_DFT_U = "r2SCAN standard runs carry no +U"
REASON_POTCAR_SET = f"POTCAR set is not {REQUIRED_POTCAR_FUNCTIONAL}"
REASON_KPOINTS = f"static k-mesh is not MP24's (KSPACING {REQUIRED_KSPACING} Å⁻¹, no KPOINTS file)"
REASON_NO_ENERGY = "no final energy"
REASON_POTCAR_UNREADABLE = "POTCARs could not be read"



@dataclass
class RunRecord:
    """One finished (or attempted) phase-diagram static."""

    job_id: str
    run_dir: str
    recipe: str | None
    potcar_functional: str | None = None
    output_dir: str | None = None
    outputs: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    @property
    def composition(self) -> dict[str, float]:
        return dict(self.outputs.get("composition") or {})

    @property
    def final_energy_ev(self) -> float | None:
        return self.outputs.get("final_energy_ev")

    @property
    def natoms(self) -> int | None:
        return self.outputs.get("natoms")

    @property
    def formula(self) -> str:
        composition = self.composition
        if not composition:
            return "?"
        from pymatgen.core import Composition

        return Composition(composition).reduced_formula


def _element_of_potcar(symbol: str) -> str:
    # vasprun potcar_symbols look like "PAW_PBE Fe_pv 02Aug2007" or "Fe_pv".
    token = symbol.split()[1] if len(symbol.split()) > 1 else symbol
    return token.split("_")[0]


def _potcar_label(symbol: str) -> str:
    parts = symbol.split()
    return parts[1] if len(parts) > 1 else symbol


def potcar_by_element(outputs: dict) -> dict[str, str]:
    return {
        _element_of_potcar(symbol): _potcar_label(symbol)
        for symbol in outputs.get("potcar_symbols") or []
    }


def kpoint_rule_reason(outputs: Mapping[str, Any]) -> str | None:
    """None if the static used MP24's k-point rule (INCAR KSPACING, no KPOINTS file), else the reason."""

    kspacing = outputs.get("incar_kspacing")
    if outputs.get("kpoints_file") is not False or not isinstance(kspacing, (int, float)):
        return REASON_KPOINTS
    if abs(float(kspacing) - REQUIRED_KSPACING) > _KSPACING_TOLERANCE:
        return REASON_KPOINTS
    return None


def per_run_reasons(record: RunRecord) -> list[str]:
    """Reasons this run cannot go on the BMD hull, before the hull-wide check."""

    if record.recipe in EARLIER_STANDARD_RECIPES:
        return [REASON_FUNCTIONAL]
    if record.recipe != REQUIRED_RECIPE:
        return [REASON_RECIPE]
    outputs = record.outputs or {}
    if not outputs or outputs.get("error"):
        detail = outputs.get("error") if outputs else None
        return [REASON_UNFINISHED + (f" ({detail})" if detail else "")]
    reasons = []
    energy = outputs.get("final_energy_ev")
    if energy is None or not outputs.get("natoms") or not outputs.get("composition"):
        reasons.append(REASON_NO_ENERGY)
    assessment = outputs.get("convergence_assessment") or {}
    if assessment.get("status") == "not_assessed":
        reasons.append(f"Convergence not assessed (BMD defect): {assessment.get('reason')}")
    elif not outputs.get("electronic_converged"):
        # Records read up to v1.11.0 (feb3628) kept an unconverged static's values.
        reasons.append(REASON_SCF)
    parameters = outputs.get("parameters") or {}
    gga = str(parameters.get("GGA") or "").strip().upper()
    metagga = str(parameters.get("METAGGA") or "").strip().upper()
    if gga not in ("", "--") or metagga != "R2SCAN" or parameters.get("LHFCALC") is True:
        reasons.append(REASON_FUNCTIONAL)
    if parameters.get("LDAU") is True:
        reasons.append(REASON_DFT_U)
    if parameters.get("IVDW") not in (None, 0):
        reasons.append(REASON_DISPERSION)
    try:
        spin = int(parameters.get("ISPIN") or 1)
    except (TypeError, ValueError):
        spin = 1
    # SOC statics run noncollinear (vasp_ncl), where ISPIN does not apply.
    noncollinear = parameters.get("LNONCOLLINEAR") is True or parameters.get("LSORBIT") is True
    if spin != 2 and not noncollinear:
        reasons.append(REASON_SPIN)
    if record.potcar_functional != REQUIRED_POTCAR_FUNCTIONAL:
        reasons.append(REASON_POTCAR_SET)
    kpoint_reason = kpoint_rule_reason(outputs)
    if kpoint_reason:
        reasons.append(kpoint_reason)
    potcars = potcar_by_element(outputs)
    if not set(record.composition) <= set(potcars):
        reasons.append(REASON_POTCAR_UNREADABLE)
    for element in record.composition:
        label = potcars.get(element)
        if label is None:
            continue
        standard = bmd_potcar_symbol(element)
        if standard is None:
            reasons.append(f"the BMD standard has no POTCAR for {element}")
        elif label != standard:
            reasons.append(f"POTCAR {label} for {element}, the standard is {standard}")
    return reasons


def select_hull_runs(records: list[RunRecord]) -> tuple[list[RunRecord], list[RunRecord]]:
    """Split records into (passing the per-run checks, excluded); excluded ones carry reasons."""

    for record in records:
        record.reasons = per_run_reasons(record)
    on_hull = [record for record in records if not record.reasons]
    # bmd-criterion: RC-004
    excluded = [record for record in records if record.reasons]
    return on_hull, excluded


__all__ = [
    "EARLIER_STANDARD_RECIPES",
    "REQUIRED_POTCAR_FUNCTIONAL",
    "REQUIRED_RECIPE",
    "RunRecord",
    "kpoint_rule_reason",
    "per_run_reasons",
    "select_hull_runs",
]
