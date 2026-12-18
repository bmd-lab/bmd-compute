"""The Phase diagram page: chemical-system input and the page payload.

Analysis only. The page reads finished BMD calculations (and optionally
Materials Project entries); it never prepares, submits or changes anything.
"""

from __future__ import annotations

import re
from typing import Callable

from phase_diagram import collector as collector_module
from phase_diagram.compatibility import (
    HULL_REQUIRED_STATIC_KPOINT_RULES,
    REQUIRED_POTCAR_FUNCTIONAL,
    select_hull_runs,
)
from phase_diagram.hull import HullEntry, build_hull
from phase_diagram.mp_reference import (
    MaterialsProjectUnavailable,
    availability as mp_availability,
    materials_project_entries,
)

PHASE_DIAGRAM_OUTPUT = "phase_diagram"
MAX_ELEMENTS = 4

_SEPARATED = re.compile(r"[\s,;/\-]+")
_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")


class ChemicalSystemError(ValueError):
    def __init__(self, message: str, suggestion: str = ""):
        super().__init__(message)
        self.message = message
        self.suggestion = suggestion


def parse_chemical_system(text: str | None) -> tuple[str, ...]:
    """``Li-Fe-O``, ``Li Fe O``, ``Li,Fe,O`` or a formula such as ``LiFeO2``."""

    from pymatgen.core import Element

    value = (text or "").strip()
    if not value:
        raise ChemicalSystemError(
            "Enter a chemical system.", "For example Li-Fe-O, or a formula such as LiFeO2."
        )
    if _SEPARATED.search(value):
        tokens = [token for token in _SEPARATED.split(value) if token]
    else:
        if _FORMULA_TOKEN.sub("", value):
            raise ChemicalSystemError(
                f"'{value}' is not a chemical system or formula.",
                "Separate element symbols with hyphens, for example Li-Fe-O.",
            )
        tokens = [symbol for symbol, _ in _FORMULA_TOKEN.findall(value)]
    elements = []
    for token in tokens:
        symbol = token[:1].upper() + token[1:].lower()
        if not Element.is_valid_symbol(symbol):
            raise ChemicalSystemError(f"'{token}' is not an element symbol.")
        if symbol not in elements:
            elements.append(symbol)
    if len(elements) > MAX_ELEMENTS:
        raise ChemicalSystemError(
            f"{len(elements)} elements entered; the phase diagram supports up to {MAX_ELEMENTS}.",
        )
    return tuple(sorted(elements, key=lambda symbol: Element(symbol).X))


def _record_row(record) -> dict:
    return {
        "job_id": record.job_id,
        "formula": record.formula if record.composition else "",
        "run_name": record.run_dir.rstrip("/").rsplit("/", 1)[-1] if record.run_dir else "",
        "reasons": list(record.reasons),
    }


def _bmd_section(elements: tuple[str, ...], collected: dict) -> dict:
    on_hull, excluded = select_hull_runs(list(collected["records"]))
    entries = [
        HullEntry(
            entry_id=f"bmd-{record.job_id}",
            composition=record.composition,
            energy_ev=float(record.final_energy_ev),
            label=f"job {record.job_id}",
            data={"job_id": record.job_id, "source": "BMD"},
        )
        for record in on_hull
    ]
    hull = build_hull(elements, entries)
    return {
        **hull,
        "excluded": [_record_row(record) for record in excluded],
        "scan": collected.get("scan") or {},
        "eligible_count": len(on_hull),
    }


def build_phase_diagram_page(
    chemical_system: str,
    *,
    include_mp: bool = True,
    refresh: bool = False,
    collect: Callable[..., dict] | None = None,
    mp_fetch: Callable | None = None,
) -> dict:
    """Payload for the template. Raises ChemicalSystemError for bad input."""

    elements = parse_chemical_system(chemical_system)
    collect = collect or collector_module.collect_runs
    try:
        collected = collect(elements, use_cache=not refresh)
        bmd = _bmd_section(elements, collected)
    except Exception as exc:  # remote trouble is shown on the page, not raised
        bmd = {
            "status": "error",
            "elements": list(elements),
            "message": f"BMD calculations could not be read from POWER ({type(exc).__name__}: {exc}).",
            "rows": [],
            "stable": [],
            "excluded": [],
            "scan": {},
            "eligible_count": 0,
        }

    mp = None
    if include_mp:
        try:
            mp_entries = materials_project_entries(elements, fetch=mp_fetch)
            mp = build_hull(elements, mp_entries)
        except MaterialsProjectUnavailable as exc:
            mp = {"status": "unavailable", "message": str(exc), "rows": [], "stable": []}

    return {
        "chemical_system": "-".join(elements),
        "entered": chemical_system,
        "elements": list(elements),
        "bmd": bmd,
        "mp": mp,
        "standard": {
            "recipe": "Relaxed Energy",
            "potcar_functional": REQUIRED_POTCAR_FUNCTIONAL,
            "static_kpoint_rules": sorted(HULL_REQUIRED_STATIC_KPOINT_RULES),
        },
    }


def phase_diagram_form_defaults() -> dict:
    available, reason = mp_availability()
    return {"mp_available": available, "mp_unavailable_reason": reason}
