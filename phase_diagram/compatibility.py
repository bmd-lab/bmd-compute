"""Which phase-diagram statics may share one convex hull.

The BMD hull combines raw energies with no correction scheme. Energies are only
comparable when they were made the same way, so every static must pass the
per-run checks below, and the statics on one hull must then agree element by
element on POTCAR and +U.

Per-run requirements (a missing value is a mismatch, never a match):

- recipe: the phase-diagram static, policy ``REQUIRED_RECIPE`` (one
  spin-polarised PBE static, no dispersion correction);
- no dispersion: no ``IVDW`` in the static's parameters;
- spin-polarised: ``ISPIN = 2``, or noncollinear (SOC statics run
  ``vasp_ncl``, where the plan's non-zero vector starting moments carry the
  spin polarisation);
- finished: the static's vasprun.xml is complete and electronically
  converged;
- functional: plain PBE (no meta-GGA, no hybrid);
- POTCAR set: ``REQUIRED_POTCAR_FUNCTIONAL``;
- static k-point rule: one of ``HULL_REQUIRED_STATIC_KPOINT_RULES`` (Lee
  Burton, 17 Dec 2026). The evidence is the final static's own KPOINTS: its
  comment names the rule, it is Gamma-centred, and its subdivisions are the
  ones the rule gives for the structure the static ran on. A run whose
  KPOINTS names the rule but has a different mesh (an explicit user k-point
  setting or the Gamma-only modifier) is excluded.

Consistency across the hull: for each element, all runs containing it must
use the same POTCAR and the same +U value (no +U counts as 0). Mixing GGA and
GGA+U energies needs a correction scheme, which v1 deliberately does not
apply. Where runs disagree, the treatment used by most runs is kept (ties: the
larger U, then the alphabetically first POTCAR) and the others are excluded
with the reason.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

from backend.calculations.phase_diagram_recipe import POLICY as REQUIRED_RECIPE
REQUIRED_POTCAR_FUNCTIONAL = "PBE_64"

# The static k-point rules a run may follow to go on the BMD hull, with each
# rule's spacing in 1/A (|b_i| without 2 pi). Add a later version here.
HULL_REQUIRED_STATIC_KPOINT_RULES: dict[str, float] = {
    "bmd_compute.static_kpoints/1": 0.020,
}

# Floating-point guard when |b_i| / spacing is an integer (as in the rule).
_CEIL_TOLERANCE = 1e-9
_U_TOLERANCE = 1e-6

REASON_RECIPE = "not a phase-diagram static of the current recipe policy"
REASON_DISPERSION = "the static used a dispersion correction (IVDW)"
REASON_SPIN = "the static was not spin-polarised (neither ISPIN = 2 nor noncollinear)"
REASON_UNFINISHED = "final static did not finish"
REASON_SCF = "final static is not electronically converged"
REASON_FUNCTIONAL = "functional is not plain PBE"
REASON_POTCAR_SET = f"POTCAR set is not {REQUIRED_POTCAR_FUNCTIONAL}"
REASON_KPOINTS_OLD = "static k-mesh predates the 0.020 Å⁻¹ standard"
REASON_KPOINTS_OVERRIDDEN = "static k-mesh overridden; does not follow the 0.020 Å⁻¹ standard"
REASON_NO_ENERGY = "no final energy"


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


def species_order(outputs: dict) -> list[str]:
    return [_element_of_potcar(symbol) for symbol in outputs.get("potcar_symbols") or []]


def potcar_by_element(outputs: dict) -> dict[str, str]:
    return {
        _element_of_potcar(symbol): _potcar_label(symbol)
        for symbol in outputs.get("potcar_symbols") or []
    }


def u_by_element(outputs: dict) -> dict[str, float]:
    """+U per element (0 where +U is off); empty if the order is unknown."""

    species = species_order(outputs)
    parameters = outputs.get("parameters") or {}
    values = parameters.get("LDAUU")
    if not parameters.get("LDAU") or not isinstance(values, list) or len(values) != len(species):
        return {element: 0.0 for element in species}
    result = {}
    for element, value in zip(species, values):
        try:
            result[element] = float(value or 0.0)
        except (TypeError, ValueError):
            result[element] = float("nan")
    return result


def rule_mesh(lattice_matrix, spacing: float) -> tuple[int, int, int]:
    """Gamma-centred subdivisions N_i = max(1, ceil(|b_i| / spacing))."""

    from pymatgen.core import Lattice

    lengths = Lattice(lattice_matrix).reciprocal_lattice_crystallographic.abc
    return tuple(max(1, int(math.ceil(length / spacing - _CEIL_TOLERANCE))) for length in lengths)


def static_kpoint_rule_reason(kpoints_text: str | None, lattice_matrix) -> str | None:
    """None if the static's KPOINTS follows a required rule, else the reason."""

    if not kpoints_text or not kpoints_text.strip():
        return REASON_KPOINTS_OLD
    comment = kpoints_text.splitlines()[0].strip()
    rule = next(
        (rule_id for rule_id in HULL_REQUIRED_STATIC_KPOINT_RULES if comment.startswith(rule_id)),
        None,
    )
    if rule is None:
        return REASON_KPOINTS_OLD
    try:
        from pymatgen.io.vasp import Kpoints

        kpoints = Kpoints.from_str(kpoints_text)
        style = getattr(kpoints.style, "name", str(kpoints.style)).lower()
        mesh = tuple(int(n) for n in kpoints.kpts[0])
        shift = tuple(float(s) for s in (kpoints.kpts_shift or (0, 0, 0)))
        expected = rule_mesh(lattice_matrix, HULL_REQUIRED_STATIC_KPOINT_RULES[rule])
    except Exception:
        return REASON_KPOINTS_OVERRIDDEN
    if style != "gamma" or any(abs(s) > 1e-9 for s in shift) or mesh != expected:
        return REASON_KPOINTS_OVERRIDDEN
    return None


def per_run_reasons(record: RunRecord) -> list[str]:
    """Reasons this run cannot go on the BMD hull, before the hull-wide check."""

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
    if not outputs.get("electronic_converged"):
        reasons.append(REASON_SCF)
    parameters = outputs.get("parameters") or {}
    gga = str(parameters.get("GGA") or "PE").strip().upper()
    metagga = str(parameters.get("METAGGA") or "").strip().upper()
    if gga not in ("PE", "--") or metagga not in ("", "NONE", "--") or parameters.get("LHFCALC") is True:
        reasons.append(REASON_FUNCTIONAL)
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
    kpoint_reason = static_kpoint_rule_reason(outputs.get("kpoints_text"), outputs.get("initial_lattice"))
    if kpoint_reason:
        reasons.append(kpoint_reason)
    return reasons


def _majority(values: Iterable, *, tie_key) -> Any:
    counts = Counter(values)
    return sorted(counts.items(), key=lambda item: (-item[1], tie_key(item[0])))[0][0]


def select_hull_runs(records: list[RunRecord]) -> tuple[list[RunRecord], list[RunRecord]]:
    """Split records into (on the hull, excluded); excluded ones carry reasons."""

    for record in records:
        record.reasons = per_run_reasons(record)
    candidates = [record for record in records if not record.reasons]

    elements = sorted({element for record in candidates for element in record.composition})
    for element in elements:
        holders = [record for record in candidates if element in record.composition]
        u_values = {id(r): u_by_element(r.outputs).get(element, float("nan")) for r in holders}
        finite = [round(u, 6) for u in u_values.values() if math.isfinite(u)]
        chosen_u = _majority(finite, tie_key=lambda u: -u) if finite else None
        potcars = {id(r): potcar_by_element(r.outputs).get(element) for r in holders}
        known = [p for p in potcars.values() if p]
        chosen_potcar = _majority(known, tie_key=lambda p: p) if known else None
        for record in holders:
            u = u_values[id(record)]
            if chosen_u is None or not math.isfinite(u) or abs(u - chosen_u) > _U_TOLERANCE:
                record.reasons.append(
                    f"{element} +U = {u:g} eV differs from the {chosen_u:g} eV used by the other runs"
                    " (GGA and GGA+U energies are not mixed)"
                    if chosen_u is not None and math.isfinite(u)
                    else f"{element} +U value could not be read"
                )
            potcar = potcars[id(record)]
            if chosen_potcar is None or potcar != chosen_potcar:
                record.reasons.append(
                    f"{element} POTCAR {potcar or 'unknown'} differs from {chosen_potcar} used by the other runs"
                )
        candidates = [record for record in candidates if not record.reasons]

    on_hull = [record for record in records if not record.reasons]
    excluded = [record for record in records if record.reasons]
    return on_hull, excluded


__all__ = [
    "HULL_REQUIRED_STATIC_KPOINT_RULES",
    "REQUIRED_POTCAR_FUNCTIONAL",
    "REQUIRED_RECIPE",
    "RunRecord",
    "per_run_reasons",
    "rule_mesh",
    "select_hull_runs",
    "static_kpoint_rule_reason",
    "u_by_element",
]
