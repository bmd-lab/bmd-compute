"""The DFT-D3 verdict for one structure-search candidate (INCAR policy v5).

Run by the launch bridge as a subprocess, with the search job's own Python
(POWER's pymatgen environment), before a candidate's last relaxation::

    python -m backend.structure_search.bridge.dispersion_check POSCAR

It prints one JSON object: BMD's dimensionality observation of the structure
(``backend.structure_dimensionality``, CrystalNN bonding with the Larsen
dimensionality) and the dispersion trigger an ordinary Relaxed Structure of
the same structure would get (``method_considerations``: 2D connectivity ->
``dispersion.two_dimensional_connectivity``, 0D -> ``dispersion.zero_dimensional_connectivity``,
otherwise none). The launcher itself stays standard-library only; pymatgen is
loaded here, in the child process, and never in the launcher.

Exit status 0 with ``"status": "observed"`` or ``"status": "analysis_failed"``;
any other exit status means the check itself could not run.
"""

from __future__ import annotations

import json
import sys
from typing import Any


def candidate_verdict(structure) -> dict[str, Any]:
    """The observation and the Relaxed Structure dispersion trigger for ``structure``."""

    import pymatgen.core

    from backend.calculations.method_considerations import (
        _is_two_dimensional_connectivity,
        _is_zero_dimensional_connectivity,
    )
    from backend.calculations.default_treatments import (
        DISPERSION_CONSIDERATION_ID,
        DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID,
    )
    from backend.structure_dimensionality import observe_structure_dimensionality

    observation = observe_structure_dimensionality(structure)
    trigger = None
    if _is_two_dimensional_connectivity(observation):
        trigger = DISPERSION_CONSIDERATION_ID
    elif _is_zero_dimensional_connectivity(observation):
        trigger = DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID
    return {
        "status": observation.status,
        "dimensionality": observation.dimensionality,
        "method_id": observation.method.id,
        "pymatgen_version": getattr(pymatgen.core, "__version__", None),
        "trigger": trigger,
    }


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m backend.structure_search.bridge.dispersion_check POSCAR", file=sys.stderr)
        return 2
    from pymatgen.core import Structure

    try:
        structure = Structure.from_file(args[0])
    except Exception as exc:  # noqa: BLE001 - any unreadable POSCAR is reported, never guessed
        print(json.dumps({"status": "unreadable_structure", "error": f"{type(exc).__name__}: {exc}"}))
        return 0
    print(json.dumps(candidate_verdict(structure), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
