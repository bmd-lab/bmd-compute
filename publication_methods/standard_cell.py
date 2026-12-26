"""Whether a band-structure cell is the Setyawan–Curtarolo standard primitive cell (web service, read-only).

The Setyawan–Curtarolo path is defined for that paper's standard primitive cell. pymatgen generates it
for whatever cell it is given and only warns when the cell differs; BMD does not standardise the cell
first. This check repeats pymatgen-core's own comparison on the recorded starting cell of the
band-structure stage: ``KPathSetyawanCurtarolo`` builds the standard primitive cell with
``SpacegroupAnalyzer.get_primitive_standard_structure(international_monoclinic=False)`` and compares
lattice matrices with ``numpy.allclose(..., atol)``. The tolerances are ``HighSymmKpath``'s defaults,
which are what ran: neither atomate2 nor BMD passes ``kpath_kwargs``.

The answer depends on the pymatgen-core and spglib releases, so the check runs only when the web
service has exactly the versions recorded for the run (the lab's runtime parity check makes them the
pinned ones). Otherwise, or when anything fails, the result is ``unchecked`` with the reason; it never
guesses. Nothing is written and nothing runs on POWER; the runtime package is unaffected.
"""

from __future__ import annotations

import warnings
from importlib import metadata

# HighSymmKpath(structure) defaults, passed unchanged to KPathSetyawanCurtarolo.
SYMPREC = 0.01
ANGLE_TOLERANCE = 5
ATOL = 1e-5
VERSIONED_PACKAGES = ("pymatgen-core", "spglib")


def installed_versions() -> dict[str, str | None]:
    versions = {}
    for package in VERSIONED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def sc_standard_cell_check(initial_structure: dict | None, recorded: dict, installed: dict | None = None) -> dict:
    """``{"status": "matches" | "differs" | "unchecked", ...}`` for one band-structure starting cell."""

    installed = installed_versions() if installed is None else installed
    if not isinstance(initial_structure, dict) or not initial_structure.get("available"):
        return {"status": "unchecked", "reason": "the starting cell of the band-structure calculation was not recorded"}
    missing = [package for package in VERSIONED_PACKAGES if not recorded.get(package)]
    if missing:
        return {"status": "unchecked", "reason": f"the {' and '.join(missing)} version was not recorded for this run"}
    differing = [f"{package} {recorded[package]} (this service has {installed.get(package) or 'none'})"
                 for package in VERSIONED_PACKAGES if installed.get(package) != recorded[package]]
    if differing:
        return {"status": "unchecked",
                "reason": "the comparison needs the recorded " + " and ".join(differing)}
    try:
        import numpy as np
        from pymatgen.core import Lattice, Structure
        from pymatgen.symmetry.kpath import KPathSetyawanCurtarolo

        structure = Structure(Lattice(initial_structure["lattice"]), initial_structure["species"],
                              initial_structure["frac_coords"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpath = KPathSetyawanCurtarolo(structure, symprec=SYMPREC, angle_tolerance=ANGLE_TOLERANCE, atol=ATOL)
        same = bool(np.allclose(structure.lattice.matrix, kpath.prim.lattice.matrix, atol=ATOL))
    except Exception as exc:  # noqa: BLE001 - reported, never raised into the page
        return {"status": "unchecked", "reason": f"the comparison failed ({type(exc).__name__})"}
    return {"status": "matches" if same else "differs",
            "versions": {package: recorded[package] for package in VERSIONED_PACKAGES}}
