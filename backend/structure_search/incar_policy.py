"""INCAR ladder for USPEX structure searches: search-grade screening and ranking.

Role (lab decision of 6 Nov 2026): this five-step ladder is retained
provisionally as the *screening and ranking* methodology of the USPEX search.
Its energies are search-grade. Every distinct candidate within 5 meV/atom
of the lowest is a finalist and receives the ordinary BMD Compute Static
Energy of its structure at the search geometry, with BMD's methodology for
that structure, SOC included (lab decision of 16 Dec 2026;
``backend.structure_search.finalists``). Automatic finalist submission is
not implemented yet.

USPEX copies ``Specific/INCAR_1 .. INCAR_N`` unchanged into every candidate's
calculation, one file per relaxation step. One INCAR set therefore has to work
for any candidate cell, and nothing in it may depend on a particular
structure (no MAGMOM, no NBANDS, a fixed KPAR, ``ISPIN = 1``). The
composition is fixed for a whole search, so values that depend only on the
composition, such as the plane-wave cutoffs, are set once per search and are
still identical for every candidate.

History: the ladder was proposed by roeeasher (5 Nov 2026, recorded on
PR #74) as:

    The final relaxation step must be consistent with the accuracy of BMD's
    Geometry Optimisation already implemented in bmd-compute. Before that,
    follow the USPEX default recommendations (manual section 3.1).

with step 4 using BMD Geometry Optimisation pass-1 INCAR settings and a
ranking single point after it, and ``KPAR = 1`` on steps 1-3, ``KPAR = 4`` on
steps 4-5 (``KPAR_BY_STEP``). On 6 Nov 2026 Lee Burton retained the ladder and
the KPAR/NCORE settings provisionally (KPAR/NCORE subject to POWER
validation), as screening only (``LAB_DECISIONS``), and set the validity
criteria of each step (``STEP_VALIDITY``).

====  =================================  ====  ======  =====  ===  ==================  =====  ======  =================  ========
step  source                             ISIF  IBRION  POTIM  NSW  ENCUT               EDIFF  EDIFFG  smearing           PREC
====  =================================  ====  ======  =====  ===  ==================  =====  ======  =================  ========
1     USPEX manual INCAR_1               4     2       0.02   65   early               1e-2   1e-1    MP, SIGMA 0.10     Low
2     USPEX manual INCAR_2               4     1       0.30   55   early               1e-3   1e-2    MP, SIGMA 0.08     Normal
3     USPEX manual INCAR_3               3     2       0.02   65   relaxation          1e-3   1e-2    MP, SIGMA 0.07     Normal
4     screening, BMD pass-1 INCAR        3     2       -      99   relaxation          1e-6   -0.01   Gauss, SIGMA 0.2   Accurate
5     BMD Static Energy (ranking)        2     -1      -      0    max(620, relax.)    1e-6   -       tetrahedron (-5)   Accurate
====  =================================  ====  ======  =====  ===  ==================  =====  ======  =================  ========

- Steps 1-3 set only what the manual's example INCARs set, plus the
  search-wide tags below: no ALGO, LREAL, LASPH, NELM or ADDGRID.
- Step 4 is a screening relaxation that *uses the INCAR settings* of BMD
  Geometry Optimisation pass 1: the INCAR BMD's own input generator writes
  for that stage for the search's elements (:func:`bmd_stage_settings`), not
  retyped here. It is not the BMD geometry relaxation: there is no pass 2, no
  adaptive cutoff probe or refinement, no Custodian, and the k-point mesh is
  USPEX's (``KresolStart``), not pymatgen's.
- Step 5 gives the energy USPEX ranks candidates by (INCAR policy v4, lab
  decision of 16 Dec 2026): BMD's Static Energy as BMD's generator writes it
  after a relaxation, at BMD's static k-point standard. USPEX ranks on VASP's
  free energy F, not E0 (Si8 pilot: individual 27 has F = -39.702683 eV and
  E0 = -39.702789 eV, and ``Individuals_extended`` shows -39.7027). With the
  tetrahedron method (``ISMEAR = -5``) there is no smearing-entropy term, so
  F = E0. Differences from the ordinary BMD Static Energy:

  - the mesh is applied by USPEX: ``KresolStart`` 0.020 for step 5
    (``MAX_KRESOL_BY_STEP``) is exactly BMD's static rule
    N_i = ceil(|b_i| / 0.020 1/A) (``backend/calculations/static_kpoints.py``);
  - ENCUT is ``max(620 eV, relaxation cutoff)``, the rule
    ``docs/methodology.md`` section 3 gives for a static after a relaxation
    without the adaptive geometry record. A search has no adaptive
    refinement, so the managed workflow's ``max(620, E0 + 150)`` does not
    apply;
  - ``ISIF = 2`` and ``IBRION = -1`` are written explicitly;
  - SOC is not applied (finalists receive it, below);
  - output-only flags (``OUTPUT_ONLY_STATIC_KEYS``) are dropped: a search
    runs thousands of calculations, and section 9 of the methodology
    excludes output-writing flags from the declared methodology.

  Versions 1-3 replaced the tetrahedron method by Gaussian ``SIGMA = 0.05``
  on the relaxation mesh (KresolStart 0.04). In the Au pilot that single
  point mis-ranked fcc by about 12 meV/atom; at spacing 0.020 with the
  tetrahedron method, 1-atom and 2-atom fcc cells agree to 0.52 meV/atom.

Cutoffs, from the search's POTCARs (:func:`search_cutoff_record`):

- "relaxation" is BMD's species-dependent relaxation cutoff,
  ``bmd_compute.plane_wave_cutoff/1``: ``ceil(1.3 x max ENMAX / 50 eV) x
  50 eV`` (the manual's "+30-40 %"). It is resolved by the same function and
  versioned ENMAX metadata as every BMD Geometry Optimisation.
- "early" is ``ceil(EARLY_STEP_ENCUT_MULTIPLIER x max ENMAX / 50 eV) x 50 eV``
  with multiplier 1.0 (the manual's "default cutoff"), so it is never below
  a POTCAR's ENMAX.

Examples: Si gives 250 / 350 / 620 eV (early / relaxation / ranking); Li2O
(Li_sv, ENMAX 499.034 eV) gives 500 / 650 / 650 eV.

Search-wide tags on every step (``search_wide_settings``): ``ISPIN = 1``
(unless BMD's treatments set it, below), ``NCORE = 4``, ``KPAR`` from
``KPAR_BY_STEP``, ``LWAVE`` and ``LCHARG`` off. No shared INCAR sets
``PSTRESS`` (pressure comes from ``ExternalPressure`` in INPUT.txt, manual
section 4.1), ``MAGMOM``, ``NBANDS`` or ``NPAR``; ``LDAU`` and ``LSORBIT``
appear only where BMD's treatments set them, and ``IVDW`` never (it reaches
a step only per candidate, below).

BMD's automatic treatments (version 3). A search uses the same automatic
treatments an ordinary BMD Desired Output calculation of its composition
gets (``docs/methodology.md`` section 2), taken from BMD's own resolver
(``default_treatments.resolve_composition_treatments``) and generators, never
from a list here. Those that depend on the composition alone are carried by
the ladder: spin polarisation, DFT+U and SOC. Each step receives what the
treatments set in the BMD stage it corresponds to:

- steps 1-4 (relaxations) receive what they set in BMD Geometry
  Optimisation (for example ``ISPIN = 2``, the ``LDAU*`` tags and
  ``LMAXMIX``; never SOC, which BMD does not apply to relaxations);
- step 5 (ranking, from BMD's Static Energy) receives what they set in the
  Static Energy, except SOC (lab decision of 16 Dec 2026): a SOC static at
  the static k-point standard costs about 15-25 min and at least 64 GB per
  small cell, and for Au SOC moved the ranking by only 0.15 meV/atom. Every
  finalist gets its SOC static from the ordinary BMD calculation of its
  structure (``backend.structure_search.finalists``).

The composition is fixed, so every candidate of a search is ranked with the
same Hamiltonian. Two parts of BMD's inputs depend on the candidate and are
provided by the launch bridge (``treatments_record``): a non-collinear step
runs ``vasp_ncl``, and the start moments BMD's generator gives each element
are written as ``MAGMOM`` for each candidate's atoms.

DFT-D3 per candidate (version 5, lab decision of 19 Dec 2026). The DFT-D3
trigger depends on a structure's bonded connectivity, so it cannot be in the
shared INCARs. The last relaxation (step :data:`DISPERSION_STEP`) of a
candidate whose connectivity is zero- or two-dimensional runs DFT-D3(BJ)
(``IVDW = 12``), decided by the same dimensionality observation and trigger
rule as an ordinary Relaxed Structure (``dispersion.zero_dimensional_connectivity``,
``dispersion.two_dimensional_connectivity``); 3D candidates never get it.
The launch bridge observes the candidate's step-4 input structure and
appends the tag (``per_candidate_dispersion_record``); an observation that
fails refuses the step. Steps 1-3 and the ranking step 5 never carry DFT-D3,
so the ranking Hamiltonian stays the same for every candidate. Finalists'
final statics carry no DFT-D3 either (phase-diagram level: PBE single points
on PBE-D3 geometries for 0D/2D candidates).
A composition BMD applies no treatment to gets exactly the version-1 ladder
apart from that per-candidate tag.

No value of the ladder is awaiting a lab decision
(:data:`VALUES_NEEDING_LAB_DECISION` is empty).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

from backend.calculations.geometry_relaxation import (
    CUTOFF_INCREMENT_EV,
    CUTOFF_RULE_ID,
    CUTOFF_RULE_VERSION,
    PROTOCOL_ID,
    PROTOCOL_VERSION,
    resolve_cutoff_record,
)
from backend.calculations.registry import CalculationValidationError
from backend.calculations.resources import DEFAULT_NCORE
from backend.calculations.static_kpoints import STATIC_KPOINT_SPACING
from backend.calculations.vasp_stage_definitions import ENCUT_STATIC_FINAL_DEFAULT
from backend.structure_search.potcar import POTCAR_FUNCTIONAL, bmd_potcar_symbols
from backend.structure_search.step_validity import STEP_VALIDITY, policy_record as step_validity_policy_record


INCAR_POLICY_ID = "bmd_compute.structure_search_incar"
# Version 2: the ranking step of a composition in BMD's SOC screen carries
# BMD's SOC treatment. Version 3: every composition-level automatic
# treatment BMD applies (spin polarisation, DFT+U, SOC) reaches the steps
# as it reaches the corresponding BMD stages (see the module docstring).
# Compositions BMD applies no treatment to get exactly the version-1 INCARs.
# Version 4 (lab decision, 16 Dec 2026): step 5 is BMD's Static Energy as
# generated, with tetrahedron smearing (no Gaussian SIGMA 0.05 override) and
# BMD's static k-point standard (KresolStart 0.020), and without SOC, which
# finalists receive from their ordinary BMD calculation.
# Version 5 (lab decision, 19 Dec 2026): step 4, the last relaxation, runs
# DFT-D3(BJ) for each candidate whose bonded connectivity is 0D or 2D, by the
# Relaxed Structure rule (``per_candidate_dispersion_record``).
INCAR_POLICY_VERSION = 5

LAB_DECISIONS = (
    {
        "topic": "INCAR ladder",
        "date": "2026-11-05",
        "decided_by": "roeeasher for the BMD Lab",
        "recorded_in": "https://github.com/bmd-lab/bmd-compute/pull/74#issuecomment-6654619861",
        "rule": (
            "The final relaxation step must be consistent with the accuracy of BMD's "
            "Geometry Optimisation already implemented in bmd-compute. Before that, "
            "follow the USPEX default recommendations (manual section 3.1)."
        ),
    },
    {
        "topic": "KPAR",
        "date": "2026-11-05",
        "decided_by": "roeeasher for the BMD Lab",
        "recorded_in": "https://github.com/bmd-lab/bmd-compute/pull/74#issuecomment-6659200162",
        "rule": "KPAR = 1 on steps 1-3, KPAR = 4 on steps 4-5.",
    },
    {
        "topic": "Role of the ladder",
        "date": "2026-11-06",
        "decided_by": "Lee Burton",
        "recorded_in": "USPEX integration step 1 (this branch)",
        "rule": (
            "Retain the five-step ladder provisionally as the search's screening and "
            "ranking methodology. It must not be described as equivalent to BMD's "
            "adaptive geometry relaxation; the five lowest-energy distinct candidates "
            "are refined afterwards with that protocol and plain-PBE static energies."
        ),
    },
    {
        "topic": "Validity of a search step",
        "date": "2026-11-06",
        "decided_by": "Lee Burton",
        "recorded_in": "USPEX integration step 1 (this branch)",
        "rule": (
            "Steps 1-3: electronic convergence required, reaching NSW allowed. "
            "Step 4: electronic and ionic convergence required. Step 5: electronic "
            "convergence and a valid ranking energy required."
        ),
    },
    {
        "topic": "KPAR and NCORE",
        "date": "2026-11-06",
        "decided_by": "Lee Burton",
        "recorded_in": "USPEX integration step 1 (this branch)",
        "rule": "Retain KPAR_BY_STEP and NCORE = 4 provisionally, subject to POWER validation.",
    },
    {
        "topic": "Methodology of searches and of finalist energies",
        "date": "2026-12-09",
        "decided_by": "Lee Burton",
        "recorded_in": "USPEX integration task: complete USPEX integration with BMD Compute's VASP methodology",
        "rule": (
            "BMD Compute's automatic VASP methodology is authoritative and unchanged. A structure's "
            "origin must not change the methodology of its final energy: finalists get the ordinary "
            "BMD Compute calculation (this supersedes 'plain-PBE static energies' above). Search "
            "fitness uses consistent energies within a search, from BMD's treatments of the composition."
        ),
    },
    {
        "topic": "Ranking step and the BMD Static standard",
        "date": "2026-12-16",
        "decided_by": "Lee Burton",
        "recorded_in": "Au structure-search investigation: definitive standards plan (draft 2, design simplified)",
        "rule": (
            "Use USPEX's own approach: its relaxation steps at BMD's geometry settings, then a final "
            "static step at the BMD Static standard (spacing 0.020 1/A ceil rule, tetrahedron, BMD's "
            "static cutoff). Ranking comes from that step; the Gaussian SIGMA 0.05 single point is removed."
        ),
    },
    {
        "topic": "SOC in the search",
        "date": "2026-12-16",
        "decided_by": "Lee Burton",
        "recorded_in": "Au structure-search investigation: decision D1 and step-5 SOC choice",
        "rule": (
            "The ranking step carries BMD's treatments of the composition except SOC. Every finalist "
            "gets an SOC static where BMD's automatic treatments require it. For Au, SOC moved the "
            "ranking by 0.15 meV/atom, well inside the finalist margin."
        ),
    },
)


# KPAR per step (lab decision, 5 Nov 2026). Evidence from POWER (#59):
# - Si8, 6x6x6 mesh (20 irreducible k-points), 48 ranks: KPAR 1 took 12.5 s,
#   KPAR 4 took 5.1 s (job 23367291, one pass).
# - KPAR 4 with fewer k-points than KPAR (Gamma only, NKPTS 1; also 2x2x2 and
#   4x4x4) ran normally and gave the same energy as KPAR 1 (job 23373151).
#   KPAR > NKPTS is therefore safe, but leaves ranks idle.
# Steps 1-3 use coarse meshes and keep KPAR 1. Steps 4-5 must meet BMD's
# k-point density (KresolStart <= 0.04), carry most of the compute, and use
# KPAR 4. These measurements come from Si8 only.
KPAR_BY_STEP: Mapping[int, int] = {1: 1, 2: 1, 3: 1, 4: 4, 5: 4}

# No ladder value is awaiting a lab decision.
VALUES_NEEDING_LAB_DECISION: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Decided parts of the policy.
# ---------------------------------------------------------------------------

# Multiplier of the early-step (1 and 2) cutoff rule:
# ENCUT = ceil(multiplier x max ENMAX / 50 eV) x 50 eV. 1.0 is the manual's
# "default cutoff": the lowest 50 eV step at or above every POTCAR's ENMAX.
EARLY_STEP_ENCUT_MULTIPLIER = 1.0

# MPI ranks of one relaxation (docs/structure_search.md section 4: 4 x 48 on
# a 192-core node; to be measured in Phase 0). The INCARs do not contain the
# rank count, but KPAR and NCORE are checked against it.
DEFAULT_RANKS_PER_RELAXATION = 48

# NCORE = 4 is BMD's fixed value (backend/calculations/resources.py). In the
# lab's August 2026 leeburton-pool VASP notes it was the best measured value,
# with moderate confidence. Those notes come from a single small cell
# (3-atom Sc2C, 65 irreducible k-points), not from search candidates, so
# they are not general results. NPAR is never set together with NCORE.

def search_wide_settings(step: int) -> dict[str, Any]:
    """Tags every step sets, whatever its source; they override the BMD stage
    values where both set a tag. Only KPAR differs between steps."""

    return {
        "ISPIN": 1,
        "NCORE": DEFAULT_NCORE,
        "KPAR": KPAR_BY_STEP[step],
        "LWAVE": False,
        "LCHARG": False,
    }

# Steps 1-3: exactly the tags of the USPEX 25.0 manual's example INCAR_1..3
# (section 3.1), as given in the lab decision. "early" and "relaxation" are
# replaced by the search's cutoffs.
MANUAL_STEPS: tuple[Mapping[str, Any], ...] = (
    {"PREC": "Low", "ENCUT": "early", "EDIFF": 1e-2, "EDIFFG": 1e-1, "NSW": 65,
     "IBRION": 2, "POTIM": 0.02, "ISIF": 4, "ISMEAR": 1, "SIGMA": 0.10},
    {"PREC": "Normal", "ENCUT": "early", "EDIFF": 1e-3, "EDIFFG": 1e-2, "NSW": 55,
     "IBRION": 1, "POTIM": 0.30, "ISIF": 4, "ISMEAR": 1, "SIGMA": 0.08},
    {"PREC": "Normal", "ENCUT": "relaxation", "EDIFF": 1e-3, "EDIFFG": 1e-2, "NSW": 65,
     "IBRION": 2, "POTIM": 0.02, "ISIF": 3, "ISMEAR": 1, "SIGMA": 0.07},
)

# Step 5 overrides of BMD's static-after-relaxation INCAR. (INCAR policy
# versions 1-3 also replaced its tetrahedron smearing by Gaussian SIGMA 0.05;
# that override was the cause of the Au pilot's ranking error and is gone.)
RANKING_IONIC: Mapping[str, Any] = {"ISIF": 2, "IBRION": -1, "NSW": 0}
# The ranking step always uses the tetrahedron method (INCAR policy v4). The
# BMD Static Energy it copies is generated for a placeholder cell of the
# formula unit; pymatgen replaces ISMEAR -5 by 0 when that cell's mesh has
# fewer than 4 k-points (large formula units, e.g. Al2(SO4)3), which would
# silently bring back Gaussian SIGMA 0.05, the Au pilot's ranking error. The
# candidate's own mesh (KresolStart 0.020) is not the placeholder's, so the
# smearing method is set here and checked, never inherited.
RANKING_ISMEAR = -5
# Output-writing flags of BMD's Static Energy that the ranking single point
# drops (docs/methodology.md section 9: not part of the declared methodology).
OUTPUT_ONLY_STATIC_KEYS = frozenset({"NEDOS", "LORBIT", "LVTOT", "LAECHG", "LELF", "LVHAR"})

# Keys that must never appear in a shared INCAR: pressure belongs in
# INPUT.txt; MAGMOM and NBANDS depend on the structure (MAGMOM is written for
# each candidate by the launch bridge); NPAR is forbidden because NCORE
# already sets the band parallelisation. LDAU and LSORBIT appear only
# when BMD's own automatic treatment of the composition sets them on that
# step (``LadderStep.treatment_keys``); IVDW never does: DFT-D3 depends on a
# structure's connectivity, so the launch bridge appends it per candidate on
# step DISPERSION_STEP only (``per_candidate_dispersion_record``).
FORBIDDEN_KEYS = frozenset({"PSTRESS", "MAGMOM", "NBANDS", "LDAU", "LSORBIT", "IVDW", "NPAR"})

# The composition-level treatments a search carries: BMD's spin-polarisation
# screen, DFT+U rule and heavy-element SOC screen (docs/methodology.md
# section 2). They are taken from BMD's resolver, never listed per element here.
COMPOSITION_TREATMENTS = ("spin.composition_screen", "dftu.mp_oxide_fluoride", "soc.heavy_elements")
# Per-candidate DFT-D3 (version 5): the step, the method and the trigger rule.
DISPERSION_STEP = 4
DISPERSION_METHOD = "dftd3-bj"
DISPERSION_TRIGGER_DIMENSIONALITIES = {0: "dispersion.zero_dimensional_connectivity",
                                       2: "dispersion.two_dimensional_connectivity"}
DISPERSION_CHECK_MODULE = "backend.structure_search.bridge.dispersion_check"
TREATMENT_SOURCE = (
    "backend.calculations.default_treatments.resolve_composition_treatments and BMD's input generators "
    "(docs/methodology.md section 2)"
)
TREATMENT_UNSUPPORTED_CODE = "treatment_not_reproducible"
# Executables (backend.workflows.VASP_STANDARD_EXECUTABLE / VASP_NCL_EXECUTABLE).
STANDARD_EXECUTABLE = "vasp_std"
NONCOLLINEAR_EXECUTABLE = "vasp_ncl"

# BMD k-point policy: Gamma-centred meshes of reciprocal density 64 points per
# reciprocal volume (pymatgen automatic_density_by_vol, which includes the 2 pi
# factor). The equivalent spacing is 64**(-1/3) = 0.25 1/A, which in USPEX's
# KresolStart units (2 pi / A) is 0.0398. Rounded meshes from pymatgen give
# 0.040-0.042 in practice; the limit below is that value rounded to 0.04.
# Steps 4 and 5 (the BMD-standard steps) must be at least this dense; steps
# 1-3 use the user's spec values. How USPEX rounds a KresolStart value to a
# mesh is not documented here; Phase 0 should compare the KPOINTS USPEX writes
# with pymatgen's mesh for the same cell.
BMD_RECIPROCAL_DENSITY = 64
BMD_EQUIVALENT_KRESOL = BMD_RECIPROCAL_DENSITY ** (-1.0 / 3.0) / (2.0 * math.pi)
BMD_STANDARD_MAX_KRESOL = 0.04
# Step 5 is BMD's Static Energy, so its mesh is BMD's static k-point standard
# (backend/calculations/static_kpoints.py): N_i = ceil(|b_i| / 0.020 1/A),
# which is exactly USPEX's KresolStart rule at 0.020 (lab decision, 16 Dec 2026).
BMD_STATIC_MAX_KRESOL = STATIC_KPOINT_SPACING

# Steps (1-based) whose KresolStart must meet BMD's k-point policy, and the
# coarsest value each step may use.
BMD_STANDARD_STEPS = (4, 5)
MAX_KRESOL_BY_STEP: Mapping[int, float] = {4: BMD_STANDARD_MAX_KRESOL, 5: BMD_STATIC_MAX_KRESOL}

ENCUT_BELOW_ENMAX_CODE = "encut_below_potcar_enmax"
POTCAR_ENMAX_MISMATCH_CODE = "potcar_enmax_differs_from_cutoff_record"
INVALID_CUTOFF_RECORD_CODE = "invalid_plane_wave_cutoff_record"
BMD_STAGE_MISMATCH_CODE = "bmd_stage_inputs_differ_from_search_record"

STEP_SOURCES = (
    "USPEX manual INCAR_1 (section 3.1)",
    "USPEX manual INCAR_2 (section 3.1)",
    "USPEX manual INCAR_3 (section 3.1)",
    f"BMD Geometry Optimisation pass-1 INCAR settings ({PROTOCOL_ID}/{PROTOCOL_VERSION}), "
    "used for screening only",
    "BMD Static Energy INCAR settings and static k-point standard (tetrahedron, "
    "KresolStart 0.020), without SOC, used for search ranking",
)
# What each step is for. Every step is search-grade; none is a BMD final result.
STEP_ROLES = (
    "screening relaxation",
    "screening relaxation",
    "screening relaxation",
    "screening relaxation",
    "search ranking single point",
)
SEARCH_ENERGY_GRADE = "search-grade"
EQUIVALENT_TO_BMD_ADAPTIVE_RELAXATION = False

# Validity of each step's VASP result as a fitness evaluation (lab decision,
# 6 Nov 2026). The policy and its check live in step_validity; the launch
# bridge applies it after every step and reports a step that fails it to
# USPEX as a failure. The validity probe on POWER (SLURM job 23406856,
# 6 Nov 2026, reference/uspex_pilot/validity_probe/results_23406856/) showed
# that USPEX 25.0 rejects such a candidate: its chain stops, it is not run
# again and it is not listed with an energy.
STEP_VALIDITY_ENFORCED = True
STEP_VALIDITY_ENFORCED_BY = "launch bridge post-step check (backend.structure_search.step_validity)"
STEP_VALIDITY_VERIFIED_ON_POWER = {
    "probe": "reference/uspex_pilot/validity_probe",
    "evidence": "reference/uspex_pilot/validity_probe/results_23406856",
    "slurm_job": "23406856",
    "date": "2026-11-06",
    "uspex_version": "25.0",
    "cases": {
        "invalid_convergence (status 118)": "rejected: chain stopped, no retry, not listed, no stale energy",
        "execution_failed (VASP status 7)": "rejected: chain stopped, no retry, not listed, no stale energy",
    },
    "not_observed": "invalid_evidence (status 119); exit status alone with the files left in place",
}
NUM_STEPS = len(STEP_SOURCES)


@dataclass(frozen=True)
class LadderStep:
    """One relaxation step of the ladder: where it comes from and its INCAR settings."""

    number: int
    source: str
    settings: Mapping[str, Any]
    treatment_keys: frozenset = frozenset()
    start_moments: Mapping[str, Any] | None = None
    noncollinear: bool = False

    @property
    def spin_orbit(self) -> bool:
        return bool(self.settings.get("LSORBIT"))


class IncarPolicyError(CalculationValidationError):
    """A structure search does not fit the INCAR ladder."""

    def __init__(self, message: str, *, code: str, suggestion: str | None = None, **details):
        super().__init__(
            message,
            suggestion=suggestion,
            diagnostic={
                "code": code,
                "policy_id": INCAR_POLICY_ID,
                "policy_version": INCAR_POLICY_VERSION,
                **details,
            },
        )
        self.code = code


def validate_parallel_tags(kpar: int, ncore: int, ranks: int) -> None:
    """Check KPAR and NCORE for a relaxation of ``ranks`` MPI ranks.

    Rules (the INCAR is identical for every candidate, so they must hold
    whatever the k-point count):

    - ``ranks`` is divisible by ``KPAR``;
    - ``ranks / KPAR`` is divisible by ``NCORE``.

    ``KPAR`` larger than a candidate's NKPTS was measured to be safe (same
    energy) but leaves ranks idle (``KPAR_BY_STEP``). Raises ``ValueError``.
    """

    for label, value in (("KPAR", kpar), ("NCORE", ncore), ("ranks", ranks)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{label} must be a whole number of at least 1, not {value!r}")
    if ranks % kpar:
        raise ValueError(f"KPAR = {kpar} does not divide the {ranks} MPI ranks of a relaxation")
    if (ranks // kpar) % ncore:
        raise ValueError(
            f"NCORE = {ncore} does not divide the {ranks // kpar} ranks per k-point group "
            f"({ranks} ranks / KPAR {kpar})"
        )


def search_cutoff_record(elements: Iterable[str], *, functional: str = POTCAR_FUNCTIONAL) -> dict[str, Any]:
    """BMD's plane-wave cutoff record for a search of ``elements``.

    The POTCAR symbols are BMD's choice for each element
    (``potcar.bmd_potcar_symbols``), and the record is resolved by
    ``geometry_relaxation.resolve_cutoff_record``, exactly as for a BMD
    Geometry Optimisation: rule ``bmd_compute.plane_wave_cutoff/1``, ENMAX
    from the versioned metadata. Raises that module's validation error if the
    metadata has no ENMAX for a symbol.
    """

    symbols = list(bmd_potcar_symbols(elements).values())
    return resolve_cutoff_record(symbols, functional=functional)


def _require_cutoff_record(record: Any) -> Mapping[str, Any]:
    rule = record.get("rule") if isinstance(record, Mapping) else None
    valid = (
        isinstance(rule, Mapping)
        and rule.get("id") == CUTOFF_RULE_ID
        and rule.get("version") == CUTOFF_RULE_VERSION
        and isinstance(record.get("ENCUT"), int)
        and not isinstance(record.get("ENCUT"), bool)
        and isinstance(record.get("max_enmax_ev"), (int, float))
        and math.isfinite(float(record["max_enmax_ev"]))
        and float(record["max_enmax_ev"]) > 0
        and isinstance(record.get("potcars"), list)
        and bool(record["potcars"])
        and isinstance(record.get("functional"), str)
    )
    if not valid:
        raise IncarPolicyError(
            "The structure-search INCARs need a resolved BMD plane-wave cutoff record "
            f"({CUTOFF_RULE_ID}/{CUTOFF_RULE_VERSION}); use search_cutoff_record().",
            code=INVALID_CUTOFF_RECORD_CODE,
        )
    return record


def early_step_encut(max_enmax_ev: float) -> int:
    """``ceil(EARLY_STEP_ENCUT_MULTIPLIER x max ENMAX / 50 eV) x 50 eV``."""

    scaled = Decimal(repr(float(max_enmax_ev))) * Decimal(repr(EARLY_STEP_ENCUT_MULTIPLIER))
    steps = (scaled / Decimal(CUTOFF_INCREMENT_EV)).to_integral_value(rounding=ROUND_CEILING)
    return int(steps) * CUTOFF_INCREMENT_EV


def ladder_cutoffs(cutoff_record: Mapping[str, Any]) -> dict[str, int]:
    """The three cutoffs of the ladder for one search (eV).

    ``early`` (steps 1-2), ``relaxation`` (steps 3-4, BMD's resolved
    relaxation cutoff) and ``ranking`` (step 5, ``max(620, relaxation)``).
    """

    record = _require_cutoff_record(cutoff_record)
    relaxation = int(record["ENCUT"])
    return {
        "early": early_step_encut(record["max_enmax_ev"]),
        "relaxation": relaxation,
        "ranking": max(ENCUT_STATIC_FINAL_DEFAULT, relaxation),
    }


def _element_of(symbol: str) -> str:
    return str(symbol).split("_", 1)[0]


def _cutoff_elements(cutoff_record: Mapping[str, Any]) -> list[str]:
    return [_element_of(row["symbol"]) for row in _require_cutoff_record(cutoff_record)["potcars"]]


def _plain(value):
    # pymatgen returns ENCUT as a float (350.0); INCARs here write whole numbers.
    if isinstance(value, float) and value.is_integer() and abs(value) >= 1:
        return int(value)
    return value


@dataclass(frozen=True)
class BmdStageInputs:
    """BMD's generated INCARs for one search composition, with and without its automatic treatments.

    ``pass_1`` and ``static`` are the INCARs of BMD Geometry Optimisation
    pass 1 and of the Static Energy after it, as an ordinary BMD calculation
    of this composition gets them (automatic treatments applied).
    ``plain_pass_1`` and ``plain_static`` are the same stages without
    treatments; their difference is what the treatments set. ``MAGMOM`` is
    taken out of every INCAR (it lists one value per atom) and kept per
    element in ``pass_1_moments`` / ``static_moments`` (None when the stage
    is neither spin-polarised nor non-collinear).
    """

    elements: tuple[str, ...]
    applied: tuple[Mapping[str, Any], ...]
    pass_1: Mapping[str, Any]
    static: Mapping[str, Any]
    plain_pass_1: Mapping[str, Any]
    plain_static: Mapping[str, Any]
    pass_1_moments: tuple | None
    static_moments: tuple | None
    ranking_static: Mapping[str, Any] = None  # type: ignore[assignment]
    ranking_static_moments: tuple | None = None


def _placeholder_structure(elements: tuple[str, ...], counts: tuple[int, ...]):
    from pymatgen.core import Lattice, Structure

    species = [element for element, count in zip(elements, counts) for _ in range(count)]
    total = len(species)
    coords = [[i / total] * 3 for i in range(total)]
    return Structure(Lattice.cubic(4.0 * total), species, coords)


def _moments_by_element(incar: Mapping[str, Any], structure, elements: tuple[str, ...]):
    """``MAGMOM`` of a generated INCAR, one value per element, or None if the stage has no moments.

    Refuses a MAGMOM that differs between atoms of one element: the launch
    bridge writes one value per element for every candidate.
    """

    magmom = incar.get("MAGMOM")
    noncollinear = bool(incar.get("LNONCOLLINEAR") or incar.get("LSORBIT"))
    if not (noncollinear or incar.get("ISPIN") == 2):
        return None  # VASP ignores MAGMOM in a non-spin-polarised collinear run
    if magmom is None or len(magmom) != len(structure):
        raise IncarPolicyError(
            f"BMD's generator wrote MAGMOM {magmom!r} for {len(structure)} atoms.",
            code=TREATMENT_UNSUPPORTED_CODE,
        )
    per_element: dict[str, Any] = {}
    for site, value in zip(structure, magmom):
        value = [float(x) for x in value] if noncollinear else float(value)
        if noncollinear and len(value) != 3:
            raise IncarPolicyError(f"BMD's non-collinear MAGMOM {magmom!r} is not three per atom.",
                                   code=TREATMENT_UNSUPPORTED_CODE)
        element = site.specie.symbol
        if per_element.setdefault(element, value) != value:
            raise IncarPolicyError(
                f"BMD's generator gives the atoms of {element} different start moments ({magmom!r}); "
                "the launch bridge writes one moment per element.",
                code=TREATMENT_UNSUPPORTED_CODE,
            )
    return tuple(per_element[element] for element in elements)


@lru_cache(maxsize=64)
def _bmd_stage_incars(
    symbols: tuple[str, ...], counts: tuple[int, ...], functional: str, metadata_digest: str
) -> BmdStageInputs:
    """BMD's generated INCARs for pass 1 and the static after it, for this composition.

    Builds a placeholder cell with the composition's formula unit and runs it
    through BMD's own path for a Desired Output: the composition-level
    automatic treatments (``default_treatments.resolve_composition_treatments``:
    element-screen spin, DFT+U, SOC; never always-on spin or the
    connectivity DFT-D3, which a placeholder cell would misjudge), the frozen cutoffs
    and BMD's input generators (POTCAR.spec mode, no POTCAR file is read).
    Only composition-level settings are used: the treatments that depend on
    composition alone (spin polarisation, DFT+U, SOC) and the INCARs. A
    treatment that depends on the structure (DFT-D3, from bonded
    connectivity) is refused here; finalists get it from the ordinary BMD
    calculation (``finalists``). ``metadata_digest`` only keys the cache.
    """

    from backend.calculations.default_treatments import resolve_composition_treatments
    from backend.calculations.geometry_relaxation import (
        freeze_plane_wave_cutoffs,
        protocol_relaxation_stages,
    )
    from dataclasses import replace

    from backend.calculations.models import Modifier, StageSpec, StageType, Theory, WorkflowSpec
    from backend.calculations.potcar_record import input_set_potcar_symbols
    from backend.generated_inputs import generated_input_stage_previews

    elements = tuple(_element_of(symbol) for symbol in symbols)
    structure = _placeholder_structure(elements, counts)
    base = WorkflowSpec(stages=(
        *protocol_relaxation_stages(),
        StageSpec(stage_type=StageType.STATIC, theory=Theory.PBE),
    ))
    resolution = resolve_composition_treatments(structure, base)
    applied = tuple(
        {"consideration_id": t.consideration_id, "name": t.display_name, "stages": list(t.stage_indices)}
        for t in resolution.applied_treatments
    )
    unexpected = sorted({t["consideration_id"] for t in applied} - set(COMPOSITION_TREATMENTS))
    if unexpected or resolution.omitted_treatments:
        raise IncarPolicyError(
            "BMD applies a treatment to this composition that a search's shared INCARs cannot carry: "
            f"{', '.join(unexpected) or 'an omitted treatment'}.",
            code=TREATMENT_UNSUPPORTED_CODE,
        )

    def previews(workflow):
        frozen = freeze_plane_wave_cutoffs(structure, workflow, potcar_functional=functional)
        return generated_input_stage_previews(structure, frozen, potcar_functional=functional)

    treated = previews(resolution.resolved_workflow)
    plain = previews(base) if applied else treated
    generated_symbols = tuple(input_set_potcar_symbols(treated[0]["input_set"]))
    if generated_symbols != symbols:
        raise IncarPolicyError(
            f"BMD's generator selected POTCARs {list(generated_symbols)}, but the search's "
            f"cutoff record has {list(symbols)}.",
            code=BMD_STAGE_MISMATCH_CODE,
        )

    def incar(preview):
        return {key: _plain(value) for key, value in dict(preview["input_set"].incar).items()}

    # The ranking step's Static Energy: every treatment BMD applies except SOC,
    # which finalists receive from their ordinary BMD calculation (lab
    # decision of 16 Dec 2026).
    resolved = resolution.resolved_workflow
    if any(Modifier.SOC in stage.modifiers for stage in resolved.stages):
        without_soc = replace(resolved, stages=tuple(
            replace(stage, modifiers=frozenset(m for m in stage.modifiers if m is not Modifier.SOC))
            for stage in resolved.stages
        ))
        ranking_preview = previews(without_soc)[2]
    else:
        ranking_preview = treated[2]

    pass_1, static, ranking_static = incar(treated[0]), incar(treated[2]), incar(ranking_preview)
    pass_1_moments = _moments_by_element(pass_1, structure, elements)
    static_moments = _moments_by_element(static, structure, elements)
    ranking_static_moments = _moments_by_element(ranking_static, structure, elements)
    stripped = [
        {key: value for key, value in settings.items() if key != "MAGMOM"}
        for settings in (pass_1, static, incar(plain[0]), incar(plain[2]), ranking_static)
    ]
    return BmdStageInputs(
        elements=elements, applied=applied,
        pass_1=stripped[0], static=stripped[1], plain_pass_1=stripped[2], plain_static=stripped[3],
        pass_1_moments=pass_1_moments, static_moments=static_moments,
        ranking_static=stripped[4], ranking_static_moments=ranking_static_moments,
    )


def bmd_stage_inputs(cutoff_record: Mapping[str, Any], *, counts: Iterable[int] | None = None) -> BmdStageInputs:
    """BMD's stage INCARs for this search's POTCARs and composition (:class:`BmdStageInputs`).

    ``counts`` are the atoms of each element in one formula unit, in the
    cutoff record's element order (default: one of each). Compositional
    treatments such as DFT+U depend on them, so a search plan always passes
    them. The pass-1 INCAR must use exactly the search's resolved relaxation
    cutoff; otherwise the two were resolved from different metadata and the
    search is refused (``BMD_STAGE_MISMATCH_CODE``).
    """

    record = _require_cutoff_record(cutoff_record)
    symbols = tuple(str(row["symbol"]) for row in record["potcars"])
    counts = tuple(int(n) for n in counts) if counts is not None else (1,) * len(symbols)
    if len(counts) != len(symbols) or any(n < 1 for n in counts):
        raise ValueError(f"counts {counts} do not match the elements of the cutoff record")
    digest = str((record.get("metadata") or {}).get("digest", ""))
    inputs = _bmd_stage_incars(symbols, counts, str(record["functional"]), digest)
    if int(inputs.pass_1.get("ENCUT", -1)) != int(record["ENCUT"]):
        raise IncarPolicyError(
            f"BMD's Geometry Optimisation resolved ENCUT {inputs.pass_1.get('ENCUT')} eV for these "
            f"POTCARs, but the search's cutoff record has {record['ENCUT']} eV.",
            code=BMD_STAGE_MISMATCH_CODE,
        )
    return inputs


def bmd_stage_settings(cutoff_record: Mapping[str, Any], *, counts: Iterable[int] | None = None) -> tuple[dict, dict]:
    """(pass-1 INCAR, static-after-relaxation INCAR) BMD writes for this search (without MAGMOM)."""

    inputs = bmd_stage_inputs(cutoff_record, counts=counts)
    return dict(inputs.pass_1), dict(inputs.static)


def _treatment_settings(treated: Mapping[str, Any], plain: Mapping[str, Any]) -> dict[str, Any]:
    """What BMD's treatments set in one stage: keys added or changed relative to the plain stage."""

    # ISPIN: BMD's SOC stages omit it (handled per step); output-only flags are not part of the ladder.
    removed = sorted(set(plain) - set(treated) - {"ISPIN"} - OUTPUT_ONLY_STATIC_KEYS)
    if removed:
        raise IncarPolicyError(
            f"BMD's treatments remove {', '.join(removed)} from a stage; the ladder cannot follow that.",
            code=TREATMENT_UNSUPPORTED_CODE,
        )
    return {key: value for key, value in treated.items() if plain.get(key, _MISSING) != value}


_MISSING = object()


def _sorted(settings: Mapping[str, Any]) -> dict[str, Any]:
    return {key: settings[key] for key in sorted(settings)}


def incar_ladder(
    cutoff_record: Mapping[str, Any],
    ranks: int = DEFAULT_RANKS_PER_RELAXATION,
    *,
    counts: Iterable[int] | None = None,
) -> tuple[LadderStep, ...]:
    """The five-step INCAR ladder for one search (see the module docstring).

    ``cutoff_record`` is the search's resolved cutoff record
    (:func:`search_cutoff_record`); ``counts`` the atoms per element of one
    formula unit (:func:`bmd_stage_inputs`). ``ranks`` is the MPI rank count
    of one relaxation; it does not change the INCARs and only checks that
    every step's KPAR and NCORE are valid for it.

    BMD's automatic treatments of the composition reach every step as they
    reach the BMD stage the step corresponds to: the relaxation steps 1-4
    get what BMD's treatments set in Geometry Optimisation, the ranking step
    5 what they set in the Static Energy.
    """

    for step in range(1, NUM_STEPS + 1):
        wide = search_wide_settings(step)
        validate_parallel_tags(wide["KPAR"], wide["NCORE"], ranks)
    cutoffs = ladder_cutoffs(cutoff_record)
    inputs = bmd_stage_inputs(cutoff_record, counts=counts)
    relaxation_treatment = _treatment_settings(inputs.pass_1, inputs.plain_pass_1)
    ranking_treatment = _treatment_settings(inputs.ranking_static, inputs.plain_static)

    manual = []
    for step in MANUAL_STEPS:
        settings = {key: (cutoffs[value] if key == "ENCUT" else value) for key, value in step.items()}
        clash = sorted(key for key in relaxation_treatment if key in settings)
        if clash:
            raise IncarPolicyError(
                f"BMD's relaxation treatment sets {', '.join(clash)}, which the manual steps also set.",
                code=TREATMENT_UNSUPPORTED_CODE,
            )
        settings.update(_sorted(relaxation_treatment))
        manual.append(settings)
    # Step 5 is BMD's Static Energy as generated (tetrahedron smearing
    # included), without SOC; its mesh is BMD's static k-point standard,
    # applied by USPEX through KresolStart (require_spec_matches_ladder).
    ranking = {
        key: value for key, value in inputs.ranking_static.items() if key not in OUTPUT_ONLY_STATIC_KEYS
    }
    ranking.update(RANKING_IONIC)
    ranking["ISMEAR"] = RANKING_ISMEAR
    ranking["ENCUT"] = cutoffs["ranking"]
    rows = (*manual, _sorted(inputs.pass_1), _sorted(ranking))
    treatments = (*[relaxation_treatment] * 4, ranking_treatment)
    moments = (*[inputs.pass_1_moments] * 4, inputs.ranking_static_moments)

    steps = []
    for index, (source, settings) in enumerate(zip(STEP_SOURCES, rows), start=1):
        noncollinear = bool(settings.get("LNONCOLLINEAR") or settings.get("LSORBIT"))
        wide = search_wide_settings(index)
        if noncollinear:
            wide.pop("ISPIN")  # BMD's SOC stages omit ISPIN (backend/workflows.py)
        elif "ISPIN" in settings:
            wide["ISPIN"] = settings["ISPIN"]  # BMD's spin treatment decides ISPIN
        merged = {key: value for key, value in settings.items() if key not in wide}
        merged.update(wide)
        step_moments = moments[index - 1]
        if (step_moments is not None) != (noncollinear or merged.get("ISPIN") == 2):
            raise IncarPolicyError(f"Step {index} has no start moments for its spin treatment.",
                                   code=TREATMENT_UNSUPPORTED_CODE)
        steps.append(LadderStep(
            number=index, source=source, settings=merged,
            treatment_keys=frozenset(treatments[index - 1]),
            start_moments=None if step_moments is None else dict(zip(inputs.elements, step_moments)),
            noncollinear=noncollinear,
        ))
    if steps[-1].settings.get("ISMEAR") != RANKING_ISMEAR:
        raise IncarPolicyError(
            f"Step {NUM_STEPS} must use the tetrahedron method (ISMEAR = {RANKING_ISMEAR}), "
            f"not ISMEAR = {steps[-1].settings.get('ISMEAR')}.",
            code=BMD_STAGE_MISMATCH_CODE,
        )
    return tuple(steps)


def require_spec_matches_ladder(spec) -> None:
    """Check a search's KresolStart values against the ladder and BMD k-point policy.

    The spec must have one KresolStart value per ladder step, and the
    BMD-standard steps must be at least as dense as BMD's k-point policy for
    the stage they correspond to (``MAX_KRESOL_BY_STEP``): step 4 BMD's
    relaxation mesh (0.04), step 5 BMD's static k-point standard (0.020).
    Steps 1-3 use the user's values.
    """

    kresol = tuple(spec.kresol_start)
    if len(kresol) != NUM_STEPS:
        raise IncarPolicyError(
            f"The search has {len(kresol)} relaxation step(s) (KresolStart values) "
            f"but the BMD INCAR ladder has {NUM_STEPS}.",
            code="step_count_mismatch",
            suggestion=f"Give exactly {NUM_STEPS} KresolStart values, one per step.",
            steps=len(kresol),
        )
    too_coarse = [
        step for step in BMD_STANDARD_STEPS
        if kresol[step - 1] > MAX_KRESOL_BY_STEP[step] + 1e-12
    ]
    if too_coarse:
        limits = ", ".join(f"step {step}: {MAX_KRESOL_BY_STEP[step]}" for step in BMD_STANDARD_STEPS)
        raise IncarPolicyError(
            f"KresolStart for step(s) {', '.join(map(str, too_coarse))} is coarser than "
            f"BMD's k-point policy allows ({limits}; x 2 pi / A).",
            code="kresol_coarser_than_bmd_policy",
            suggestion=f"Use KresolStart of at most {limits}.",
            steps=too_coarse,
        )


def require_encut_covers_enmax(
    largest_enmax_ev: float,
    cutoff_record: Mapping[str, Any],
    ranks: int = DEFAULT_RANKS_PER_RELAXATION,
) -> None:
    """Refuse a search whose POTCARs need a higher cutoff than some step uses.

    ``largest_enmax_ev`` is the largest ENMAX (eV) of the search's POTCARs,
    for example ``potcar.max_enmax(write_specific_potcars(...))``. Every
    step's ENCUT must be at least that value. With the current cutoff rules
    this always holds; the check is a safety net. A failing search is
    refused with code ``ENCUT_BELOW_ENMAX_CODE``; the cutoff is never raised
    here.
    """

    enmax = float(largest_enmax_ev)
    if not math.isfinite(enmax) or enmax <= 0:
        raise ValueError(f"largest_enmax_ev must be a positive number, not {largest_enmax_ev!r}")
    below = [
        {"step": step.number, "encut": step.settings["ENCUT"]}
        for step in incar_ladder(cutoff_record, ranks)
        if float(step.settings["ENCUT"]) < enmax
    ]
    if below:
        steps = ", ".join(str(row["step"]) for row in below)
        cutoffs = ", ".join(f"{row['encut']} eV" for row in below)
        raise IncarPolicyError(
            f"The plane-wave cutoff of step(s) {steps} ({cutoffs}) is below the largest "
            f"ENMAX of this search's POTCARs ({enmax:g} eV).",
            code=ENCUT_BELOW_ENMAX_CODE,
            largest_enmax_ev=enmax,
            steps=[row["step"] for row in below],
        )


def require_potcars_match_cutoff_record(
    potcar_records: Iterable[Mapping[str, Any]],
    cutoff_record: Mapping[str, Any],
) -> None:
    """Check the copied POTCARs against the ENMAX values the cutoffs were resolved from.

    ``potcar_records`` come from ``potcar.write_specific_potcars`` (ENMAX read
    from the files VASP will use); ``cutoff_record`` from
    :func:`search_cutoff_record` (ENMAX from the versioned metadata). They
    must name the same POTCAR symbols with the same ENMAX, otherwise the
    cutoffs were computed for different POTCARs and the search is refused.
    """

    record = _require_cutoff_record(cutoff_record)
    expected = {str(row["symbol"]): float(row["ENMAX"]) for row in record.get("potcars", [])}
    found = {str(row["potcar_symbol"]): float(row["enmax"]) for row in potcar_records}
    differing = sorted(
        symbol for symbol in set(expected) | set(found)
        if symbol not in expected or symbol not in found
        or abs(expected[symbol] - found[symbol]) > 1e-6
    )
    if differing:
        raise IncarPolicyError(
            "The POTCAR files do not match the ENMAX metadata the plane-wave cutoffs "
            f"were resolved from ({', '.join(differing)}).",
            code=POTCAR_ENMAX_MISMATCH_CODE,
            suggestion="Regenerate the POTCAR ENMAX metadata from the POWER library.",
            symbols=differing,
            expected={symbol: expected.get(symbol) for symbol in differing},
            found={symbol: found.get(symbol) for symbol in differing},
        )


def render_incar(settings: Mapping[str, Any], *, treatment_keys: Iterable[str] = ()) -> str:
    """INCAR text with one ``KEY = value`` line per setting, in the given order.

    ``treatment_keys`` admits otherwise forbidden keys that BMD's automatic
    treatments set on this step (``LDAU``, ``LSORBIT``); ``MAGMOM`` is never
    admitted (the launch bridge writes it per candidate).
    """

    allowed = frozenset(treatment_keys) - {"MAGMOM"}
    forbidden = sorted((FORBIDDEN_KEYS - allowed) & set(settings))
    if forbidden:
        raise ValueError(f"Structure-search INCARs must not set {', '.join(forbidden)}")
    return "".join(f"{key} = {_incar_value(value)}\n" for key, value in settings.items())


def incar_texts(
    cutoff_record: Mapping[str, Any],
    ranks: int = DEFAULT_RANKS_PER_RELAXATION,
    *,
    counts: Iterable[int] | None = None,
) -> dict[str, str]:
    """``{"INCAR_1": text, ...}`` for every ladder step of one search."""

    return {
        f"INCAR_{step.number}": render_incar(step.settings, treatment_keys=step.treatment_keys)
        for step in incar_ladder(cutoff_record, ranks, counts=counts)
    }


def write_incar_files(
    specific_dir: str | Path,
    cutoff_record: Mapping[str, Any],
    ranks: int = DEFAULT_RANKS_PER_RELAXATION,
    *,
    counts: Iterable[int] | None = None,
) -> list[Path]:
    """Write ``INCAR_1 .. INCAR_N`` for one search into ``specific_dir`` (which must exist)."""

    paths = []
    for name, text in incar_texts(cutoff_record, ranks, counts=counts).items():
        path = Path(specific_dir) / name
        path.write_text(text, encoding="utf-8")
        paths.append(path)
    return paths


def treatments_record(
    cutoff_record: Mapping[str, Any], *, counts: Iterable[int] | None = None
) -> dict[str, Any] | None:
    """BMD's automatic treatments of this search's composition and how each step carries them.

    None when BMD applies none (the search's INCARs are then the plain
    ladder). Per step: the INCAR keys the treatments set, the executable
    (``vasp_ncl`` for a non-collinear step) and the start moments per element
    that the launch bridge writes as ``MAGMOM`` for each candidate.
    """

    inputs = bmd_stage_inputs(cutoff_record, counts=counts)
    if not inputs.applied:
        return None
    ladder = incar_ladder(cutoff_record, counts=counts)
    return {
        "source": TREATMENT_SOURCE,
        "applied": [dict(t) for t in inputs.applied],
        "elements": list(inputs.elements),
        "formula_unit_counts": None if counts is None else [int(n) for n in counts],
        "rule": "steps 1-4 carry BMD's Geometry Optimisation treatments; step 5 BMD's Static Energy treatments except SOC (finalists receive SOC)",
        "steps": [
            {
                "step": step.number,
                "treatment_settings": {key: step.settings.get(key) for key in sorted(step.treatment_keys)},
                "executable": NONCOLLINEAR_EXECUTABLE if step.noncollinear else STANDARD_EXECUTABLE,
                "noncollinear": step.noncollinear,
                "start_moments": None if step.start_moments is None else dict(step.start_moments),
            }
            for step in ladder
        ],
        "per_candidate_incar": "MAGMOM: each element's start moment for each of its atoms, in the "
                               "candidate POSCAR's order, appended by the launch bridge",
        "verified_on_power": False,
    }


def per_candidate_dispersion_record() -> dict[str, Any]:
    """How the launch bridge decides DFT-D3 for each candidate's last relaxation (INCAR policy v5).

    The trigger ids and the dimensionality method are BMD's own (the ones an
    ordinary Relaxed Structure uses), so a candidate's verdict is the verdict
    a direct calculation of that structure would get.
    """

    from backend.calculations import dispersion, method_considerations
    from backend.calculations.default_treatments import (
        DISPERSION_CONSIDERATION_ID,
        DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID,
    )
    from backend.structure_dimensionality import METHOD_ID

    if set(DISPERSION_TRIGGER_DIMENSIONALITIES.values()) != {
            DISPERSION_CONSIDERATION_ID, DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID}:
        raise IncarPolicyError("the per-candidate DFT-D3 triggers are not BMD's dispersion triggers",
                               code=BMD_STAGE_MISMATCH_CODE)
    effect = next(dict(row["incar_effect"]) for row in dispersion.dispersion_method_options(include_incar_effect=True)
                  if row["value"] == DISPERSION_METHOD)
    return {
        "step": DISPERSION_STEP,
        "method": DISPERSION_METHOD,
        "incar_effect": effect,
        "trigger_by_dimensionality": {str(d): trigger for d, trigger in sorted(DISPERSION_TRIGGER_DIMENSIONALITIES.items())},
        "observation": {"method_id": METHOD_ID, "applied_to": "the candidate's step-4 input structure (POSCAR)",
                        "checked_by": DISPERSION_CHECK_MODULE},
        "on_analysis_failed": "the step is refused (status 126) and USPEX treats the candidate as failed",
        "never_on_steps": [step for step in range(1, len(STEP_ROLES) + 1) if step != DISPERSION_STEP],
        "rule_source": "method_considerations dispersion triggers, as in an ordinary Relaxed Structure",
        "method_considerations_policy_version": method_considerations.POLICY_VERSION,
        "lab_decision": {
            "topic": "DFT-D3 in structure searches",
            "date": "2026-12-19",
            "decided_by": "Lee Burton",
            "rule": "the last ladder relaxation runs DFT-D3(BJ) per candidate when the candidate is 0D or 2D "
                    "(the Relaxed Structure rule); steps 1-3 and the ranking stay D3-free; the finalist's "
                    "final static strips D3 (phase-diagram level)",
        },
    }


def incar_policy_record(
    cutoff_record: Mapping[str, Any],
    ranks: int = DEFAULT_RANKS_PER_RELAXATION,
    *,
    counts: Iterable[int] | None = None,
) -> dict[str, Any]:
    """JSON-safe record of one search's ladder, for provenance.

    ``plane_wave_cutoff`` is the resolved cutoff record unchanged, in the same
    form BMD freezes into a Geometry Optimisation stage. ``step_4_incar_source``
    records that step 4 uses that protocol's pass-1 INCAR settings for
    screening only (it is not the protocol), and which search-wide tags the
    search adds to or changes in BMD's generated pass-1 INCAR (KPAR).
    ``energy_grade`` and ``equivalent_to_bmd_adaptive_relaxation`` mark every
    energy of the ladder as search-grade; ``step_validity`` is the lab's
    validity policy and whether it is enforced yet. ``bmd_treatments``
    (only when BMD applies any) is :func:`treatments_record`.
    """

    ladder = incar_ladder(cutoff_record, ranks, counts=counts)
    pass_1, _ = bmd_stage_settings(cutoff_record, counts=counts)
    step_4 = ladder[3].settings
    additions = {key: value for key, value in step_4.items() if pass_1.get(key, object()) != value}
    treatments = treatments_record(cutoff_record, counts=counts)
    return {
        "policy_id": INCAR_POLICY_ID,
        "policy_version": INCAR_POLICY_VERSION,
        "lab_decisions": [dict(decision) for decision in LAB_DECISIONS],
        "ranks_per_relaxation": ranks,
        "plane_wave_cutoff": dict(_require_cutoff_record(cutoff_record)),
        "cutoffs": ladder_cutoffs(cutoff_record),
        "energy_grade": SEARCH_ENERGY_GRADE,
        "equivalent_to_bmd_adaptive_relaxation": EQUIVALENT_TO_BMD_ADAPTIVE_RELAXATION,
        "step_4_incar_source": {
            "id": PROTOCOL_ID,
            "version": PROTOCOL_VERSION,
            "pass": 1,
            "use": "INCAR settings only; screening relaxation, not the BMD protocol",
            "search_wide_additions": additions,
        },
        "step_validity": {
            **step_validity_policy_record(),
            "enforced": STEP_VALIDITY_ENFORCED,
            "enforced_by": STEP_VALIDITY_ENFORCED_BY,
            "verified_on_power": STEP_VALIDITY_VERIFIED_ON_POWER,
        },
        "kpar_by_step": dict(KPAR_BY_STEP),
        "steps": [
            {
                "step": step.number,
                "role": STEP_ROLES[step.number - 1],
                "source": step.source,
                "incar": dict(step.settings),
            }
            for step in ladder
        ],
        "bmd_standard_steps": list(BMD_STANDARD_STEPS),
        "bmd_standard_max_kresol": BMD_STANDARD_MAX_KRESOL,
        "max_kresol_by_step": {str(step): value for step, value in MAX_KRESOL_BY_STEP.items()},
        "values_needing_lab_decision": dict(VALUES_NEEDING_LAB_DECISION),
        "per_candidate_dispersion": per_candidate_dispersion_record(),
        **({"bmd_treatments": treatments} if treatments else {}),
    }


def _incar_value(value) -> str:
    if isinstance(value, bool):
        return ".TRUE." if value else ".FALSE."
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        # A vector tag such as SAXIS is written as VASP reads it: "0 0 1".
        return " ".join(_incar_value(item) for item in value)
    return str(value)


__all__ = [
    "DISPERSION_METHOD",
    "DISPERSION_STEP",
    "DISPERSION_TRIGGER_DIMENSIONALITIES",
    "per_candidate_dispersion_record",
    "BMD_EQUIVALENT_KRESOL",
    "BMD_STAGE_MISMATCH_CODE",
    "BMD_STANDARD_MAX_KRESOL",
    "BMD_STATIC_MAX_KRESOL",
    "MAX_KRESOL_BY_STEP",
    "BMD_STANDARD_STEPS",
    "DEFAULT_RANKS_PER_RELAXATION",
    "EARLY_STEP_ENCUT_MULTIPLIER",
    "ENCUT_BELOW_ENMAX_CODE",
    "KPAR_BY_STEP",
    "FORBIDDEN_KEYS",
    "INCAR_POLICY_ID",
    "INCAR_POLICY_VERSION",
    "INVALID_CUTOFF_RECORD_CODE",
    "IncarPolicyError",
    "LAB_DECISIONS",
    "LadderStep",
    "MANUAL_STEPS",
    "NONCOLLINEAR_EXECUTABLE",
    "NUM_STEPS",
    "OUTPUT_ONLY_STATIC_KEYS",
    "POTCAR_ENMAX_MISMATCH_CODE",
    "RANKING_IONIC",
    "RANKING_ISMEAR",
    "EQUIVALENT_TO_BMD_ADAPTIVE_RELAXATION",
    "SEARCH_ENERGY_GRADE",
    "COMPOSITION_TREATMENTS",
    "STANDARD_EXECUTABLE",
    "TREATMENT_UNSUPPORTED_CODE",
    "BmdStageInputs",
    "bmd_stage_inputs",
    "STEP_ROLES",
    "STEP_SOURCES",
    "STEP_VALIDITY",
    "STEP_VALIDITY_ENFORCED",
    "STEP_VALIDITY_ENFORCED_BY",
    "STEP_VALIDITY_VERIFIED_ON_POWER",
    "VALUES_NEEDING_LAB_DECISION",
    "bmd_stage_settings",
    "early_step_encut",
    "incar_ladder",
    "incar_policy_record",
    "incar_texts",
    "ladder_cutoffs",
    "render_incar",
    "require_encut_covers_enmax",
    "require_potcars_match_cutoff_record",
    "require_spec_matches_ladder",
    "search_cutoff_record",
    "search_wide_settings",
    "treatments_record",
    "validate_parallel_tags",
    "write_incar_files",
]
