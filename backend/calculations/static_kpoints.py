"""BMD Static Energy k-point standard: a Gamma-centred mesh at spacing 0.020 1/A.

Rule (``bmd_compute.static_kpoints`` version 1): for the structure the
Static Energy actually runs on, each subdivision is

    N_i = max(1, ceil(|b_i| / 0.020 1/A))

where ``|b_i|`` is the length of reciprocal-lattice vector ``i`` *without* the
factor 2 pi (pymatgen ``reciprocal_lattice_crystallographic``). The mesh is
Gamma-centred. This is the rule USPEX applies to ``KresolStart`` and VASP to
``KSPACING = 2 pi x 0.020 = 0.1257`` with ``KGAMMA = .TRUE.``; BMD writes the
explicit KPOINTS file so the mesh is recorded and resources can be sized.

It replaces the earlier pymatgen reciprocal density 64 for every semilocal
(PBE-family) Static Energy, final and preparatory. Hybrid-functional
(HSE06) statics keep their existing mesh: the decision of 16 Dec 2026 was
made and validated for PBE statics, and a hybrid static costs far more per
k-point (see ``docs/methodology.md`` section 4).

Evidence (Au structure-search investigation, Dec 2026, POWER):

- fcc Au, 1-atom vs 2-atom cells of the same crystal: 5.5 meV/atom apart at
  spacing 0.04, 1.85 at 0.028 and 0.52 at 0.020; identical copies at 0.020
  agree to 0.125 meV/atom;
- the same cell-consistency test at BMD's previous mesh (reciprocal density
  64): Cu 4.2, Si 0.52 (4.7 absolute), MgO 0.009 meV/atom; at 0.020 every
  system passes.

The explicit user k-point options and the Gamma-only modifier still take
precedence (``user_kpoints_settings``).

Smearing (BMD standard rule ``bmd_compute.static_smearing``,
``backend.calculations.bmd_standard``): the Static Energy uses the
tetrahedron method (ISMEAR = -5). On a mesh with fewer than 4 k-points, where
the tetrahedron method cannot be used, the generator itself sets ISMEAR = 0
and keeps the stage's SIGMA, so pymatgen's "too few k-points" substitution is
never relied on. The values are the ones pymatgen substituted before; the rule
is now BMD's, declared and versioned.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

STATIC_KPOINT_RULE_ID = "bmd_compute.static_kpoints"
STATIC_KPOINT_RULE_VERSION = 1
# Spacing in 1/A without the factor 2 pi (USPEX KresolStart units).
STATIC_KPOINT_SPACING = 0.020
# Guard against floating-point noise when |b_i| / spacing is an integer.
_CEIL_TOLERANCE = 1e-9

LAB_DECISION = {
    "topic": "Static Energy k-point mesh",
    "date": "2026-12-16",
    "decided_by": "Lee Burton",
    "rule": (
        "Every BMD Static Energy uses a Gamma-centred mesh with "
        "N_i = ceil(|b_i| / 0.020 1/A) (|b_i| without 2 pi), the same rule as "
        "USPEX KresolStart; uniform for all materials (no band-gap-dependent rule)."
    ),
}


def static_mesh(structure: Any, spacing: float = STATIC_KPOINT_SPACING) -> tuple[int, int, int]:
    """Return the Gamma-centred subdivisions of the static k-point rule."""

    if not spacing > 0:
        raise ValueError(f"k-point spacing must be positive, not {spacing!r}")
    lengths = structure.lattice.reciprocal_lattice_crystallographic.abc
    return tuple(  # type: ignore[return-value]
        max(1, int(math.ceil(length / spacing - _CEIL_TOLERANCE))) for length in lengths
    )


def static_kpoints(structure: Any, spacing: float = STATIC_KPOINT_SPACING):
    """Return the KPOINTS of the static k-point rule for ``structure``."""

    from pymatgen.io.vasp import Kpoints

    mesh = static_mesh(structure, spacing)
    kpoints = Kpoints.gamma_automatic(mesh)
    kpoints.comment = (
        f"{STATIC_KPOINT_RULE_ID}/{STATIC_KPOINT_RULE_VERSION}: Gamma-centred, "
        f"N_i = ceil(|b_i| / {spacing} 1/A)"
    )
    return kpoints


def rule_record() -> dict:
    """The rule as recorded in methodology descriptions and plans."""

    return {
        "rule_id": STATIC_KPOINT_RULE_ID,
        "version": STATIC_KPOINT_RULE_VERSION,
        "mesh": "Gamma-centred",
        "spacing_per_angstrom": STATIC_KPOINT_SPACING,
        "spacing_convention": "reciprocal-lattice vector length without 2 pi (USPEX KresolStart)",
        "subdivisions": "N_i = max(1, ceil(|b_i| / spacing))",
        "equivalent_vasp": "KSPACING = 0.1257 (2 pi x 0.020), KGAMMA = .TRUE.",
        "applies_to": "every semilocal (PBE-family) Static Energy, final and preparatory",
        "not_applied_to": "hybrid-functional (HSE06) Static Energy",
        "overridden_by": "explicit user k-point options and the Gamma-only modifier",
        "lab_decision": dict(LAB_DECISION),
    }


GENERATOR_CLASS_NAME = "BmdStaticSetGenerator"


def bmd_static_generator_class(base_class=None):
    """Return the atomate2 static generator whose default mesh is this rule.

    ``base_class`` is atomate2's ``StaticSetGenerator`` (imported when not
    given; atomate2 is imported only when the class is first needed). The
    mesh is computed from the structure passed to ``get_input_set``, that is
    the structure the stage actually runs on (for example the relaxed
    structure of a preceding Geometry Optimisation), not the submitted one.
    """

    if base_class is None:
        from atomate2.vasp.sets.core import StaticSetGenerator as base_class
    return _bmd_static_generator_class(base_class)


@lru_cache(maxsize=None)
def _bmd_static_generator_class(base_class):
    # A plain subclass: it adds no fields, so it keeps the base class's
    # dataclass ``__init__`` and MSONable serialisation unchanged.
    class BmdStaticSetGenerator(base_class):
        @property
        def kpoints_updates(self):
            return static_kpoints(self.structure)

        @property
        def incar(self):
            # BMD standard static smearing rule: decided here, from the mesh
            # this input set writes, before pymatgen would substitute it.
            from backend.calculations.bmd_standard import kpoint_count, static_smearing_for_mesh

            updates = static_smearing_for_mesh(
                (self.user_incar_settings or {}).get("ISMEAR"),
                kpoint_count(self.kpoints),
            )
            if not updates:
                return super().incar
            requested = self.user_incar_settings
            self.user_incar_settings = {**requested, **updates}
            try:
                return super().incar
            finally:
                self.user_incar_settings = requested

    BmdStaticSetGenerator.__module__ = __name__
    BmdStaticSetGenerator.__name__ = GENERATOR_CLASS_NAME
    BmdStaticSetGenerator.__qualname__ = GENERATOR_CLASS_NAME
    BmdStaticSetGenerator.__doc__ = bmd_static_generator_class.__doc__
    return BmdStaticSetGenerator


def __getattr__(name: str):
    # Resolve serialized ``@class`` names without importing atomate2 eagerly.
    if name == GENERATOR_CLASS_NAME:
        return bmd_static_generator_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "GENERATOR_CLASS_NAME",
    "LAB_DECISION",
    "STATIC_KPOINT_RULE_ID",
    "STATIC_KPOINT_RULE_VERSION",
    "STATIC_KPOINT_SPACING",
    "bmd_static_generator_class",
    "rule_record",
    "static_kpoints",
    "static_mesh",
]
