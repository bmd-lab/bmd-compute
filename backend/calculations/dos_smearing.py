"""Semi-local (PBEsol) Density of States smearing: BMD's small-mesh rule, set by BMD.

The PBEsol Density of States stage restarts from the preceding Static Energy
and keeps its smearing: the tetrahedron method with Bloechl corrections
(ISMEAR = -5, BMD standard rule ``bmd_compute.static_smearing``,
``backend.calculations.bmd_standard``). The tetrahedron method needs at least
4 k-points. On a smaller uniform mesh (a molecule or slab in a large box, or
the Gamma-only modifier) pymatgen used to replace ISMEAR = -5 with
ISMEAR = 0 itself, with only a warning, so the DOS input BMD records was not
the one VASP ran.

This generator applies the same rule as the Static Energy
(``static_kpoints.BmdStaticSetGenerator``) from the mesh the input set
writes: below 4 k-points it sets ISMEAR = 0 and keeps the stage's SIGMA,
before pymatgen would substitute anything. The generated values are the same
as before; the decision is now BMD's, declared and recorded. HSE06 DOS stages
are unchanged (``HSEBSSetGenerator``, BMD's HSE DOS settings).
"""

from __future__ import annotations

from functools import lru_cache

GENERATOR_CLASS_NAME = "BmdDosSetGenerator"


def bmd_dos_generator_class(base_class=None):
    """Return the atomate2 uniform non-SCF generator with BMD's smearing rule.

    ``base_class`` is atomate2's ``NonSCFSetGenerator`` (imported when not
    given; atomate2 is imported only when the class is first needed).
    """

    if base_class is None:
        from atomate2.vasp.sets.core import NonSCFSetGenerator as base_class
    return _bmd_dos_generator_class(base_class)


@lru_cache(maxsize=None)
def _bmd_dos_generator_class(base_class):
    # A plain subclass: it adds no fields, so it keeps the base class's
    # dataclass ``__init__`` and MSONable serialisation unchanged.
    class BmdDosSetGenerator(base_class):
        @property
        def incar(self):
            # BMD standard smearing rule, decided from the mesh this input set
            # writes, before pymatgen's too-few-k-points substitution.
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

    BmdDosSetGenerator.__module__ = __name__
    BmdDosSetGenerator.__name__ = GENERATOR_CLASS_NAME
    BmdDosSetGenerator.__qualname__ = GENERATOR_CLASS_NAME
    BmdDosSetGenerator.__doc__ = bmd_dos_generator_class.__doc__
    return BmdDosSetGenerator


def __getattr__(name: str):
    # Resolve serialized ``@class`` names without importing atomate2 eagerly.
    if name == GENERATOR_CLASS_NAME:
        return bmd_dos_generator_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "GENERATOR_CLASS_NAME",
    "bmd_dos_generator_class",
]
