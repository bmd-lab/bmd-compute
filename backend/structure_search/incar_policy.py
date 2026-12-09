"""INCAR ladder for USPEX structure searches: search-grade screening and ranking.

Role (lab decision of 6 Nov 2026): this five-step ladder is retained
provisionally as the *screening and ranking* methodology of the USPEX search.
Its energies are search-grade. It is **not** BMD's geometry relaxation: the
five lowest-energy distinct candidates are to be refined afterwards with BMD's
adaptive geometry relaxation (``bmd_compute.geometry_relaxation/1`` with
``bmd_compute.geometry_convergence/1``) and ranked by consistent plain-PBE
static energies. That finalist stage is not implemented yet.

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
5     search ranking single point        2     -1      -      0    max(620, relax.)    1e-6   -       Gauss, SIGMA 0.05  Accurate
====  =================================  ====  ======  =====  ===  ==================  =====  ======  =================  ========

- Steps 1-3 set only what the manual's example INCARs set, plus the
  search-wide tags below: no ALGO, LREAL, LASPH, NELM or ADDGRID.
- Step 4 is a screening relaxation that *uses the INCAR settings* of BMD
  Geometry Optimisation pass 1: the INCAR BMD's own input generator writes
  for that stage for the search's elements (:func:`bmd_stage_settings`), not
  retyped here. It is not the BMD geometry relaxation: there is no pass 2, no
  adaptive cutoff probe or refinement, no Custodian, and the k-point mesh is
  USPEX's (``KresolStart``), not pymatgen's.
- Step 5 gives the search-grade energy USPEX ranks candidates by. USPEX ranks on VASP's
  free energy F, not E0 (Si8 pilot: individual 27 has F = -39.702683 eV and
  E0 = -39.702789 eV, and ``Individuals_extended`` shows -39.7027). With
  step 4's SIGMA 0.2, the smearing-entropy term in F would favour metallic
  candidates, so a single point with Gaussian SIGMA 0.05 follows. Its other
  settings are those BMD's generator writes for a Static Energy after a
  relaxation (including ADDGRID), except:

  - ENCUT is ``max(620 eV, relaxation cutoff)``, the rule
    ``docs/methodology.md`` section 3 gives for a static after a relaxation
    without the adaptive geometry record. A search has no adaptive
    refinement, so the managed workflow's ``max(620, E0 + 150)`` does not
    apply;
  - Gaussian ``SIGMA = 0.05`` replaces the tetrahedron method
    (``ISMEAR = -5``), which candidates with coarse meshes can have too few
    k-points for;
  - ``ISIF = 2`` and ``IBRION = -1`` are written explicitly;
  - output-only flags (``OUTPUT_ONLY_STATIC_KEYS``) are dropped: a search
    runs thousands of calculations, and section 9 of the methodology
    excludes output-writing flags from the declared methodology.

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

Search-wide tags on every step (``search_wide_settings``): ``ISPIN = 1``,
``NCORE = 4``, ``KPAR`` from ``KPAR_BY_STEP``, ``LWAVE`` and ``LCHARG`` off. No step sets ``PSTRESS`` (pressure comes from ``ExternalPressure`` in
INPUT.txt, manual section 4.1), ``MAGMOM``, ``NBANDS``, ``NPAR``, ``LDAU``
or ``IVDW``, and no step sets ``LSORBIT`` except the SOC ranking step below.

Spin-orbit coupling (version 2). BMD's automatic SOC treatment
(``docs/methodology.md`` section 2) applies to a composition in BMD's
heavy-element screen (``method_considerations.SOC_TRIGGER_ELEMENT_CLASSES``)
and adds SOC to every PBE stage except Geometry Optimisation. The ladder
follows it unchanged: steps 1-4 are relaxations and stay without SOC, as
BMD's relaxation does; step 5, which takes its settings from BMD's Static
Energy, is generated by BMD's own generator with BMD's own SOC treatment
(``default_treatments._apply_soc``), so it carries exactly the SOC tags an
ordinary BMD static writes (``LSORBIT``, ``LNONCOLLINEAR``, ``ISYM = 0``,
``SAXIS``, ``GGA_COMPAT``, no ``ISPIN``). The composition is fixed, so every
candidate of a search is ranked with the same Hamiltonian; SOC and non-SOC
energies are never compared. Two parts of BMD's SOC static depend on the
candidate and cannot be in a shared INCAR, so the launch bridge provides
them per candidate (``soc_record``): the step runs ``vasp_ncl``, and the
start moments BMD writes (``MAGMOM`` of zero, three components per atom)
are appended to the candidate's INCAR. A composition outside the screen
gets exactly the version-1 ladder.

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
from backend.calculations.vasp_stage_definitions import ENCUT_STATIC_FINAL_DEFAULT
from backend.structure_search.potcar import POTCAR_FUNCTIONAL, bmd_potcar_symbols
from backend.structure_search.step_validity import STEP_VALIDITY, policy_record as step_validity_policy_record


INCAR_POLICY_ID = "bmd_compute.structure_search_incar"
# Version 2: the ranking step of a composition in BMD's SOC screen carries
# BMD's SOC treatment (see the module docstring). Other compositions get
# exactly the version-1 INCARs.
INCAR_POLICY_VERSION = 2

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

# Step 5 overrides of BMD's static-after-relaxation INCAR.
RANKING_SMEARING: Mapping[str, Any] = {"ISMEAR": 0, "SIGMA": 0.05}
RANKING_IONIC: Mapping[str, Any] = {"ISIF": 2, "IBRION": -1, "NSW": 0}
# Output-writing flags of BMD's Static Energy that the ranking single point
# drops (docs/methodology.md section 9: not part of the declared methodology).
OUTPUT_ONLY_STATIC_KEYS = frozenset({"NEDOS", "LORBIT", "LVTOT", "LAECHG", "LELF", "LVHAR"})

# Keys that must never appear: pressure belongs in INPUT.txt; MAGMOM and
# NBANDS depend on the structure and cannot be shared by every candidate; and
# DFT+U and dispersion corrections are not part of v1 searches. SOC
# (LSORBIT) appears only on a step that carries BMD's SOC treatment
# (``LadderStep.spin_orbit``). NPAR is forbidden because NCORE already sets
# the band parallelisation and the two must not be combined.
FORBIDDEN_KEYS = frozenset({"PSTRESS", "MAGMOM", "NBANDS", "LDAU", "LSORBIT", "IVDW", "NPAR"})
SOC_KEYS = frozenset({"LSORBIT"})

# Spin-orbit coupling. Which steps get it is BMD's own rule: _apply_soc adds
# SOC to every stage except relaxations, so of the ladder only the ranking
# single point (from BMD's Static Energy) receives it.
SOC_STEPS = (5,)
# Executable of a non-collinear step (backend.workflows.VASP_NCL_EXECUTABLE).
NONCOLLINEAR_EXECUTABLE = "vasp_ncl"
SOC_SOURCE = "backend.calculations.default_treatments._apply_soc (docs/methodology.md section 2)"
SOC_UNSUPPORTED_CODE = "soc_treatment_not_reproducible"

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

# Steps (1-based) whose KresolStart must meet BMD_STANDARD_MAX_KRESOL.
BMD_STANDARD_STEPS = (4, 5)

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
    "BMD Static Energy INCAR settings with Gaussian SIGMA 0.05, used for search ranking only",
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
    spin_orbit: bool = False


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


def soc_screen_elements(elements: Iterable[str]) -> list[str]:
    """The elements of a search that BMD's heavy-element SOC screen flags.

    BMD's own screen (``method_considerations.SOC_TRIGGER_ELEMENT_CLASSES``),
    the one its automatic SOC treatment uses; there is no list here.
    """

    from backend.calculations.method_considerations import SOC_TRIGGER_ELEMENT_CLASSES

    return [str(symbol) for symbol in elements if str(symbol) in SOC_TRIGGER_ELEMENT_CLASSES]


def _cutoff_elements(cutoff_record: Mapping[str, Any]) -> list[str]:
    return [_element_of(row["symbol"]) for row in _require_cutoff_record(cutoff_record)["potcars"]]


def _plain(value):
    # pymatgen returns ENCUT as a float (350.0); INCARs here write whole numbers.
    if isinstance(value, float) and value.is_integer() and abs(value) >= 1:
        return int(value)
    return value


@lru_cache(maxsize=32)
def _bmd_stage_incars(symbols: tuple[str, ...], functional: str, metadata_digest: str) -> tuple[dict, dict]:
    """BMD's generated INCARs for pass 1 and the static after it, for these POTCARs.

    Builds a placeholder cell with one atom of each element and asks BMD's
    own input generators (POTCAR.spec mode, no POTCAR file is read) for the
    INCARs of a BMD Standard Geometry Relaxation followed by a PBE Static
    Energy. Only composition-level settings are used from them: every key
    that depends on a structure is either absent for a non-magnetic PBE
    stage or forbidden by FORBIDDEN_KEYS. ``metadata_digest`` only keys the
    cache, so a change of ENMAX metadata regenerates the INCARs.

    For a composition in BMD's SOC screen the workflow first receives BMD's
    automatic SOC treatment (``default_treatments._apply_soc``), as an
    ordinary BMD calculation of the composition does; it must land on the
    static only. The static's ``MAGMOM`` (start moments, three per atom)
    depends on the atom count, so it is checked to be all zero and left out:
    the launch bridge writes the same zero moments for each candidate.
    """

    from pymatgen.core import Lattice, Structure

    from backend.calculations.geometry_relaxation import (
        freeze_plane_wave_cutoffs,
        protocol_relaxation_stages,
    )
    from backend.calculations.models import StageSpec, StageType, Theory, WorkflowSpec
    from backend.calculations.potcar_record import input_set_potcar_symbols
    from backend.generated_inputs import generated_input_stage_previews

    elements = [_element_of(symbol) for symbol in symbols]
    coords = [[i / len(elements)] * 3 for i in range(len(elements))]
    structure = Structure(Lattice.cubic(4.0 * len(elements)), elements, coords)
    workflow = WorkflowSpec(stages=(
        *protocol_relaxation_stages(),
        StageSpec(stage_type=StageType.STATIC, theory=Theory.PBE),
    ))
    if soc_screen_elements(elements):
        from backend.calculations.default_treatments import _apply_soc

        stages, treatment, omission = _apply_soc(workflow.stages)
        if treatment is None or omission is not None or tuple(treatment.stage_indices) != (len(stages),):
            raise IncarPolicyError(
                "BMD's SOC treatment does not apply to the static stage alone, so the search "
                "ladder cannot reproduce it.",
                code=SOC_UNSUPPORTED_CODE,
            )
        workflow = WorkflowSpec(stages=stages)
    workflow = freeze_plane_wave_cutoffs(structure, workflow, potcar_functional=functional)
    previews = generated_input_stage_previews(structure, workflow, potcar_functional=functional)
    generated_symbols = tuple(input_set_potcar_symbols(previews[0]["input_set"]))
    if generated_symbols != symbols:
        raise IncarPolicyError(
            f"BMD's generator selected POTCARs {list(generated_symbols)}, but the search's "
            f"cutoff record has {list(symbols)}.",
            code=BMD_STAGE_MISMATCH_CODE,
        )
    pass_1 = {key: _plain(value) for key, value in dict(previews[0]["input_set"].incar).items()}
    static = {key: _plain(value) for key, value in dict(previews[2]["input_set"].incar).items()}
    if static.get("LSORBIT"):
        magmom = static.pop("MAGMOM", None)
        moments = [
            component
            for site in (magmom or [])
            for component in (site if isinstance(site, (list, tuple)) else [site])
        ]
        if len(moments) != 3 * len(structure) or any(float(value) != 0.0 for value in moments):
            raise IncarPolicyError(
                f"BMD's SOC static writes MAGMOM {magmom!r}; the search can only reproduce zero "
                "start moments (three per atom).",
                code=SOC_UNSUPPORTED_CODE,
            )
    return pass_1, static


def bmd_stage_settings(cutoff_record: Mapping[str, Any]) -> tuple[dict, dict]:
    """(pass-1 INCAR, static-after-relaxation INCAR) BMD writes for this search's POTCARs.

    The pass-1 INCAR must use exactly the search's resolved relaxation cutoff;
    otherwise the two were resolved from different metadata and the search is
    refused (``BMD_STAGE_MISMATCH_CODE``).
    """

    record = _require_cutoff_record(cutoff_record)
    symbols = tuple(str(row["symbol"]) for row in record["potcars"])
    digest = str((record.get("metadata") or {}).get("digest", ""))
    pass_1, static = _bmd_stage_incars(symbols, str(record["functional"]), digest)
    if int(pass_1.get("ENCUT", -1)) != int(record["ENCUT"]):
        raise IncarPolicyError(
            f"BMD's Geometry Optimisation resolved ENCUT {pass_1.get('ENCUT')} eV for these "
            f"POTCARs, but the search's cutoff record has {record['ENCUT']} eV.",
            code=BMD_STAGE_MISMATCH_CODE,
        )
    return dict(pass_1), dict(static)


def _sorted(settings: Mapping[str, Any]) -> dict[str, Any]:
    return {key: settings[key] for key in sorted(settings)}


def incar_ladder(
    cutoff_record: Mapping[str, Any],
    ranks: int = DEFAULT_RANKS_PER_RELAXATION,
) -> tuple[LadderStep, ...]:
    """The five-step INCAR ladder for one search (see the module docstring).

    ``cutoff_record`` is the search's resolved cutoff record
    (:func:`search_cutoff_record`). ``ranks`` is the MPI rank count of one
    relaxation; it does not change the INCARs and only checks that every
    step's KPAR and NCORE are valid for it.
    """

    for step in range(1, NUM_STEPS + 1):
        wide = search_wide_settings(step)
        validate_parallel_tags(wide["KPAR"], wide["NCORE"], ranks)
    cutoffs = ladder_cutoffs(cutoff_record)
    pass_1, static = bmd_stage_settings(cutoff_record)

    manual = [
        {key: (cutoffs[value] if key == "ENCUT" else value) for key, value in step.items()}
        for step in MANUAL_STEPS
    ]
    ranking = {key: value for key, value in static.items() if key not in OUTPUT_ONLY_STATIC_KEYS}
    ranking.update(RANKING_IONIC)
    ranking.update(RANKING_SMEARING)
    ranking["ENCUT"] = cutoffs["ranking"]
    rows = (*manual, _sorted(pass_1), _sorted(ranking))

    steps = []
    for index, (source, settings) in enumerate(zip(STEP_SOURCES, rows), start=1):
        spin_orbit = bool(settings.get("LSORBIT"))
        if spin_orbit != (index in SOC_STEPS and bool(soc_screen_elements(_cutoff_elements(cutoff_record)))):
            raise IncarPolicyError(
                f"Step {index} {'has' if spin_orbit else 'lacks'} BMD's SOC treatment, contrary to "
                "BMD's rule for this composition.",
                code=SOC_UNSUPPORTED_CODE,
            )
        wide = search_wide_settings(index)
        if spin_orbit:
            # BMD's SOC stages omit ISPIN (backend/workflows.py SOC settings).
            wide.pop("ISPIN")
        merged = {key: value for key, value in settings.items() if key not in wide}
        merged.update(wide)
        steps.append(LadderStep(number=index, source=source, settings=merged, spin_orbit=spin_orbit))
    return tuple(steps)


def require_spec_matches_ladder(spec) -> None:
    """Check a search's KresolStart values against the ladder and BMD k-point policy.

    The spec must have one KresolStart value per ladder step, and the
    BMD-standard steps (4 and 5) must be at least as dense as BMD's k-point
    policy. Steps 1-3 use the user's values.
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
        if kresol[step - 1] > BMD_STANDARD_MAX_KRESOL + 1e-12
    ]
    if too_coarse:
        raise IncarPolicyError(
            f"KresolStart for step(s) {', '.join(map(str, too_coarse))} is coarser than "
            f"BMD's k-point policy allows ({BMD_STANDARD_MAX_KRESOL} x 2 pi / A).",
            code="kresol_coarser_than_bmd_policy",
            suggestion=f"Use KresolStart of at most {BMD_STANDARD_MAX_KRESOL} for steps "
                       f"{', '.join(map(str, BMD_STANDARD_STEPS))}.",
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


def render_incar(settings: Mapping[str, Any], *, spin_orbit: bool = False) -> str:
    """INCAR text with one ``KEY = value`` line per setting, in the given order.

    ``spin_orbit`` admits the SOC keys, for a step carrying BMD's SOC treatment.
    """

    forbidden = sorted((FORBIDDEN_KEYS - (SOC_KEYS if spin_orbit else frozenset())) & set(settings))
    if forbidden:
        raise ValueError(f"Structure-search INCARs must not set {', '.join(forbidden)}")
    return "".join(f"{key} = {_incar_value(value)}\n" for key, value in settings.items())


def incar_texts(
    cutoff_record: Mapping[str, Any],
    ranks: int = DEFAULT_RANKS_PER_RELAXATION,
) -> dict[str, str]:
    """``{"INCAR_1": text, ...}`` for every ladder step of one search."""

    return {
        f"INCAR_{step.number}": render_incar(step.settings, spin_orbit=step.spin_orbit)
        for step in incar_ladder(cutoff_record, ranks)
    }


def write_incar_files(
    specific_dir: str | Path,
    cutoff_record: Mapping[str, Any],
    ranks: int = DEFAULT_RANKS_PER_RELAXATION,
) -> list[Path]:
    """Write ``INCAR_1 .. INCAR_N`` for one search into ``specific_dir`` (which must exist)."""

    paths = []
    for name, text in incar_texts(cutoff_record, ranks).items():
        path = Path(specific_dir) / name
        path.write_text(text, encoding="utf-8")
        paths.append(path)
    return paths


def soc_record(cutoff_record: Mapping[str, Any]) -> dict[str, Any] | None:
    """How a search carries BMD's SOC treatment, or None outside BMD's SOC screen.

    ``noncollinear_steps`` run ``NONCOLLINEAR_EXECUTABLE``, and the launch
    bridge appends ``per_candidate_incar`` to each such step's INCAR (the
    atom count is the candidate's POSCAR's).
    """

    elements = soc_screen_elements(_cutoff_elements(cutoff_record))
    if not elements:
        return None
    steps = [step.number for step in incar_ladder(cutoff_record) if step.spin_orbit]
    return {
        "applied": True,
        "consideration_id": "soc.heavy_elements",
        "trigger_elements": elements,
        "screen": "method_considerations.SOC_TRIGGER_ELEMENT_CLASSES",
        "source": SOC_SOURCE,
        "bmd_rule": "SOC on every PBE stage except Geometry Optimisation",
        "noncollinear_steps": steps,
        "steps_without_soc": [n for n in range(1, NUM_STEPS + 1) if n not in steps],
        "executable": NONCOLLINEAR_EXECUTABLE,
        "per_candidate_incar": {
            "MAGMOM": "3 x NIONS zeros (BMD's zero start moments), appended by the launch bridge",
        },
        "verified_on_power": False,
    }


def incar_policy_record(
    cutoff_record: Mapping[str, Any],
    ranks: int = DEFAULT_RANKS_PER_RELAXATION,
) -> dict[str, Any]:
    """JSON-safe record of one search's ladder, for provenance.

    ``plane_wave_cutoff`` is the resolved cutoff record unchanged, in the same
    form BMD freezes into a Geometry Optimisation stage. ``step_4_incar_source``
    records that step 4 uses that protocol's pass-1 INCAR settings for
    screening only (it is not the protocol), and which search-wide tags the
    search adds to or changes in BMD's generated pass-1 INCAR (KPAR).
    ``energy_grade`` and ``equivalent_to_bmd_adaptive_relaxation`` mark every
    energy of the ladder as search-grade; ``step_validity`` is the lab's
    validity policy and whether it is enforced yet.
    """

    ladder = incar_ladder(cutoff_record, ranks)
    pass_1, _ = bmd_stage_settings(cutoff_record)
    step_4 = ladder[3].settings
    additions = {key: value for key, value in step_4.items() if pass_1.get(key, object()) != value}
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
        "values_needing_lab_decision": dict(VALUES_NEEDING_LAB_DECISION),
        **({"spin_orbit_coupling": soc} if (soc := soc_record(cutoff_record)) else {}),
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
    "BMD_EQUIVALENT_KRESOL",
    "BMD_STAGE_MISMATCH_CODE",
    "BMD_STANDARD_MAX_KRESOL",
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
    "RANKING_SMEARING",
    "EQUIVALENT_TO_BMD_ADAPTIVE_RELAXATION",
    "SEARCH_ENERGY_GRADE",
    "SOC_KEYS",
    "SOC_STEPS",
    "SOC_UNSUPPORTED_CODE",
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
    "soc_record",
    "soc_screen_elements",
    "validate_parallel_tags",
    "write_incar_files",
]
