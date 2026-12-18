"""Materials Project comparison hull (optional; never mixed with BMD entries).

Materials Project serves its GGA/GGA+U entries with its own MP2020 corrections
already applied, so its hull is internally consistent. BMD's energies are made
with different inputs (PBE_64 POTCARs, BMD's +U gate, k-point and cutoff
standards), so the two are shown side by side, not on one hull.

Available only when the deployment has the ``mp-api`` package and an
``MP_API_KEY`` in its environment. The key is never shown or logged.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Callable

from phase_diagram.hull import HullEntry

MP_THERMO_TYPE = "GGA_GGA+U"


class MaterialsProjectUnavailable(RuntimeError):
    """The Materials Project comparison cannot be shown here."""


def availability() -> tuple[bool, str]:
    if not (os.environ.get("MP_API_KEY") or "").strip():
        return False, "this BMD Compute deployment has no Materials Project API key configured"
    if importlib.util.find_spec("mp_api") is None:
        return False, "the mp-api package is not installed on this BMD Compute deployment"
    return True, ""


def _default_fetch(elements: tuple[str, ...]):
    from mp_api.client import MPRester

    with MPRester(os.environ["MP_API_KEY"].strip()) as rester:
        return rester.get_entries_in_chemsys(
            list(elements),
            additional_criteria={"thermo_types": [MP_THERMO_TYPE]},
        )


def materials_project_entries(
    elements: tuple[str, ...],
    *,
    fetch: Callable[[tuple[str, ...]], list] | None = None,
) -> list[HullEntry]:
    if fetch is None:
        available, reason = availability()
        if not available:
            raise MaterialsProjectUnavailable(reason)
        fetch = _default_fetch
    try:
        entries = fetch(tuple(elements))
    except MaterialsProjectUnavailable:
        raise
    except Exception as exc:
        raise MaterialsProjectUnavailable(
            f"the Materials Project request failed ({type(exc).__name__})"
        ) from None
    result = []
    for entry in entries or []:
        composition = {el.symbol: float(amount) for el, amount in entry.composition.items()}
        result.append(
            HullEntry(
                entry_id=str(entry.entry_id),
                composition=composition,
                energy_ev=float(entry.energy),
                label=str(entry.entry_id),
                data={"source": "Materials Project"},
            )
        )
    return result
