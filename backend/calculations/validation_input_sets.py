"""Input sets of the Machine API validation plans (r2SCAN spec PR 8; ``validation_plans``).

MP24's relax and static sets with every KSPACING multiplied by ``kspacing_factor``. They are kept apart from
``validation_plans`` so that the registry, which the standard-library-only capability producer imports, does
not import pymatgen. Plans that use them are "not the BMD standard".
"""

from __future__ import annotations

from dataclasses import dataclass

from pymatgen.io.vasp.sets import MP24RelaxSet, MP24StaticSet


@dataclass
class ScaledKspacingMP24RelaxSet(MP24RelaxSet):
    """MP24RelaxSet with its KSPACING multiplied by ``kspacing_factor``."""

    kspacing_factor: float = 1.0

    @property
    def kspacing_update(self):
        return super().kspacing_update * self.kspacing_factor


@dataclass
class ScaledKspacingMP24StaticSet(MP24StaticSet):
    """MP24StaticSet with its KSPACING multiplied by ``kspacing_factor``."""

    kspacing_factor: float = 1.0

    @property
    def kspacing_update(self):
        return super().kspacing_update * self.kspacing_factor
