"""Convex hull and phase-diagram payload from compatible entries (pymatgen)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

LOGGER = logging.getLogger(__name__)

# Unstable entries up to this far above the hull are drawn in the plot (eV/atom).
PLOT_UNSTABLE_CUTOFF_EV = 0.2


@dataclass
class HullEntry:
    entry_id: str
    composition: dict[str, float]
    energy_ev: float
    label: str = ""
    data: dict[str, Any] = field(default_factory=dict)


def missing_endpoints(elements: tuple[str, ...], entries: list[HullEntry]) -> list[str]:
    present = {
        next(iter(entry.composition))
        for entry in entries
        if len([el for el, amount in entry.composition.items() if amount > 0]) == 1
    }
    return [element for element in elements if element not in present]


def _decomposition_text(decomposition: dict) -> str:
    parts = []
    for entry, fraction in sorted(decomposition.items(), key=lambda item: -item[1]):
        parts.append(f"{fraction:.3f} {entry.composition.reduced_formula}")
    return " + ".join(parts)


def _plot_json(phase_diagram) -> str | None:
    if len(phase_diagram.elements) < 2 or len(phase_diagram.elements) > 4:
        return None
    try:
        from pymatgen.analysis.phase_diagram import PDPlotter

        figure = PDPlotter(
            phase_diagram,
            backend="plotly",
            # bmd-criterion: RC-006
            show_unstable=PLOT_UNSTABLE_CUTOFF_EV,
        ).get_plot()
        # Safe inside an inline <script> element.
        return figure.to_json().replace("</", "<\\/")
    except Exception:  # plotting is a convenience; the table is the result
        LOGGER.exception("Phase-diagram plot failed.")
        return None


def build_hull(elements: tuple[str, ...], entries: list[HullEntry], *, with_plot: bool = True) -> dict:
    """Build the phase diagram; returns a template-ready payload.

    ``status`` is ``"ok"``, ``"missing_endpoints"`` or ``"empty"``. (Up to v1.11.0,
    feb3628, ``refused_hull`` also gave ``"mixed_treatments"`` when runs disagreed on
    POTCAR; such runs are now excluded one by one.)

    Without an energy for every pure element no hull can be built, but every
    compatible static is still returned as a row (formula, energy per atom,
    source) with the hull fields null (audit item 27, 28 Dec 2026; up to v1.11.0
    there were no rows).
    """

    if not entries:
        return {"status": "empty", "elements": list(elements), "rows": [], "stable": []}
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    from pymatgen.core import Composition, Element

    missing = missing_endpoints(elements, entries)
    if missing:
        rows = []
        for entry in entries:
            composition = Composition(entry.composition)
            rows.append(
                {
                    "entry_id": entry.entry_id,
                    "label": entry.label,
                    "formula": composition.reduced_formula,
                    "natoms": int(round(composition.num_atoms)),
                    "energy_per_atom_ev": round(entry.energy_ev / composition.num_atoms, 6),
                    "formation_energy_per_atom_ev": None,
                    "e_above_hull_mev": None,
                    "stable": None,
                    "decomposition": None,
                    **entry.data,
                }
            )
        rows.sort(key=lambda row: (row["formula"], row["energy_per_atom_ev"], row["entry_id"]))
        return {
            "status": "missing_endpoints",
            "elements": list(elements),
            "missing_endpoints": missing,
            "rows": rows,
            "stable": [],
        }

    from pymatgen.entries.computed_entries import ComputedEntry

    computed = [
        ComputedEntry(
            Composition(entry.composition),
            entry.energy_ev,
            entry_id=entry.entry_id,
            data={"label": entry.label, **entry.data},
        )
        for entry in entries
    ]
    phase_diagram = PhaseDiagram(computed, elements=[Element(el) for el in elements])
    rows = []
    for entry, source in zip(computed, entries):
        decomposition, e_above_hull = phase_diagram.get_decomp_and_e_above_hull(entry, allow_negative=True)
        rows.append(
            {
                "entry_id": entry.entry_id,
                "label": source.label,
                "formula": entry.composition.reduced_formula,
                "natoms": int(round(entry.composition.num_atoms)),
                "energy_per_atom_ev": round(entry.energy_per_atom, 6),
                "formation_energy_per_atom_ev": round(phase_diagram.get_form_energy_per_atom(entry), 6),
                "e_above_hull_mev": round(1000.0 * max(e_above_hull, 0.0), 1),
                "stable": entry in phase_diagram.stable_entries,
                "decomposition": "" if entry in phase_diagram.stable_entries else _decomposition_text(decomposition),
                **source.data,
            }
        )
    rows.sort(key=lambda row: (row["e_above_hull_mev"], row["formula"], row["entry_id"]))
    stable = sorted(
        {row["formula"] for row in rows if row["stable"]},
        key=lambda formula: (len(Composition(formula).elements), formula),
    )
    payload = {
        "status": "ok",
        "elements": list(elements),
        "rows": rows,
        "stable": stable,
        "plot_json": _plot_json(phase_diagram) if with_plot else None,
        # A display choice of the plot only (the table lists every phase).
        "plot_unstable_cutoff_ev": PLOT_UNSTABLE_CUTOFF_EV if with_plot else None,
    }
    return payload


def plot_figure(payload: dict) -> dict | None:
    """The Plotly figure as a dict (tests and debugging)."""

    text = payload.get("plot_json")
    return json.loads(text) if text else None
