"""INCAR ladder for USPEX structure searches: search-grade screening and ranking.

Role (lab decision of 6 Nov 2026): this five-step ladder is the *screening
and ranking* methodology of the USPEX search. Its energies are search-grade.
Every candidate within 5 meV/atom of the lowest is a finalist (BMD groups
none; finalist selection policy 2, 28 Dec 2026) and receives the ordinary BMD Compute calculation of its structure at the search
geometry (``backend.structure_search.finalists``), SOC included where BMD
applies it.

INCAR policy 6 (BMD standard 3, r2SCAN spec PR 6; Lee Burton's decisions
Q-D1 to Q-D4 of 27 Dec 2026, recorded in spec section 11): the ladder is the
MP24 r2SCAN standard that every ordinary BMD calculation runs
(``backend.calculations.r2scan_standard``), after two cheap USPEX screening
steps:

====  =====================================  ============================  ==========================
step  source                                 settings                      k-point mesh
====  =====================================  ============================  ==========================
1     USPEX manual INCAR_1 (section 3.1)     the manual's tags, PBEsol     USPEX ``KresolStart``
2     USPEX manual INCAR_2 (section 3.1)     the manual's tags, PBEsol     USPEX ``KresolStart``
3     MP24 PBEsol pre-relaxation             ``MP24PreRelaxMaker``'s INCAR  ``KSPACING`` 0.22
4     MP24 r2SCAN relaxation                 ``MP24RelaxMaker``'s INCAR     ``KSPACING`` from step 3's gap
5     MP24 r2SCAN static (ranking)           ``MP24StaticMaker``'s INCAR    ``KSPACING`` from step 4's gap
====  =====================================  ============================  ==========================

- **Steps 1-2 (Q-D1).** Exactly the tags of the USPEX 25.0 manual's example
  INCAR_1 and INCAR_2, with the functional set to PBEsol (``GGA = PS``) and
  the "early" cutoff on the MP24 POTCARs' ENMAX. They are cheap screening
  relaxations; step 3 starts from their structures.
- **Steps 3-5 are the MP24 jobs' own INCARs**, read from the input set
  generator BMD's ordinary calculations use
  (``r2scan_standard.input_set_generator``) for the search's composition, so
  the search and an ordinary calculation cannot drift apart. Step 4 runs
  without a further pre-relaxation, because step 3 is the pre-relaxation.
  The settings are never retyped here.
- **Search-wide tags** (:func:`search_wide_settings`) override them where
  both set a tag: ``NCORE`` (BMD's fixed value, as in ordinary runs),
  ``KPAR`` from :data:`KPAR_BY_STEP`, ``LWAVE`` and ``LCHARG`` off (a search
  keeps no wavefunctions or charge densities; step 4 starts from scratch,
  which changes only the starting point), and ``ISPIN = 2`` on every step
  (MP24's own value on steps 3-5).
- **Step 5 (Q-D3)** drops MP24's output-only flags
  (:data:`OUTPUT_ONLY_STATIC_KEYS`: ``LELF``, ``LAECHG``, ``LVTOT``, ...),
  because a search runs thousands of calculations, so ``KPAR`` stays 4
  (``LELF`` would force 1). Energies are unchanged. It keeps MP24's
  tetrahedron method (``ISMEAR = -5``), which is set and checked
  (:data:`RANKING_ISMEAR`).
- **No step carries DFT+U, DFT-D3 or SOC.** The MP24 standard has no +U
  and no dispersion; SOC reaches finalists only (lab decision of
  16 Dec 2026). Finalists get the phase-diagram static of their structure.

Per candidate, the launch bridge adds what depends on the cell
(:func:`per_candidate_record`):

- ``MAGMOM``: MP24's start moment of each element (pymatgen's PBE64Base
  table) for each of the candidate's atoms, on every step;
- ``KSPACING`` on steps 3-5 (USPEX's KPOINTS file is set aside, because
  VASP reads a KPOINTS file in preference to ``KSPACING``): 0.22 on step 3
  (no previous job, as MP24's pre-relaxation), then from the previous
  step's band gap by MP24's own rule (``MP24RelaxSet.kspacing_update``,
  read through the MP24 generator with the previous step as ``prev_dir``,
  exactly as atomate2 does between jobs);
- Custodian's corrections on steps 3-5 (Q-D2, Q-D4): Custodian's own
  ``VaspErrorHandler`` for the ``tet`` and ``dentet`` errors and its
  ``KspacingMetalHandler``, run on the finished step, with the step rerun
  in the same CalcFold after a correction (at most atomate2's
  ``VASP_CUSTODIAN_MAX_ERRORS`` corrections). ``LargeSigmaHandler`` and the
  other handlers of an ordinary run are not reproduced.

Gap-dependent meshes mean candidates of one composition can be ranked on
different meshes (a metal at 0.22, an insulator at up to 0.5). MP24 does the
same in the Materials Project's own data; it is the method Lee signed.

History: INCAR policy 1-5 (v1.11.0 and earlier) ran PBE with the USPEX
manual's INCAR_1-3, BMD's Geometry Optimisation pass-1 INCAR on step 4 and
BMD's Static Energy on step 5, with BMD's composition-level treatments
(spin screen, DFT+U, SOC) and per-candidate DFT-D3 (version 5); the
module's history is in git and in the records of those searches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

from backend.calculations.geometry_relaxation import (
    POTCAR_RECORD_SCHEMA,
    POTCAR_RECORD_SCHEMA_VERSION,
    resolve_potcar_record,
)
from backend.calculations.registry import CalculationValidationError
from backend.calculations.resources import DEFAULT_NCORE
from backend.structure_search.potcar import POTCAR_FUNCTIONAL, POTCAR_SYMBOL_SET, bmd_potcar_symbols
from backend.structure_search.step_validity import STEP_VALIDITY, policy_record as step_validity_policy_record


INCAR_POLICY_ID = "bmd_compute.structure_search_incar"
# Version 2: the ranking step of a composition in BMD's SOC screen carries
# BMD's SOC treatment. Version 3: every composition-level automatic
# treatment BMD applies (spin polarisation, DFT+U, SOC) reaches the steps.
# Version 4 (lab decision, 16 Dec 2026): step 5 is BMD's Static Energy as
# generated, with tetrahedron smearing and BMD's static k-point standard,
# without SOC. Version 5 (lab decision, 19 Dec 2026): per-candidate
# DFT-D3(BJ) on step 4 for 0D/2D candidates.
# Version 6 (BMD standard 3, r2SCAN spec PR 6; Lee Burton, 27 Dec 2026,
# Q-D1 to Q-D4): steps 1-2 the manual's screening in PBEsol, steps 3-5 the
# MP24 r2SCAN standard's three jobs with per-candidate KSPACING from the
# previous step's gap and Custodian's tet/dentet/KspacingMetal corrections;
# MP24 POTCARs; no DFT+U, DFT-D3 or SOC on any step.
INCAR_POLICY_VERSION = 6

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
        "topic": "What decides a search step's validity (step validity policy 2)",
        "date": "2026-12-28",
        "decided_by": "Lee Burton",
        "recorded_in": "bmd-compute returns-results PR, item 4 (reachability list approved 28 Dec 2026)",
        "rule": (
            "Only VASP's exit status, a readable vasprun.xml and the 6 Nov rules decide. BMD's own OUTCAR "
            "energy-agreement, CONTCAR atom-count and file-size checks are removed; a rule that cannot be "
            "applied, or a failure of BMD's check, is recorded not assessed and the step counts."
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
    {
        "topic": "Search ladder under the MP24 r2SCAN standard (Q-D1)",
        "date": "2026-12-27",
        "decided_by": "Lee Burton",
        "recorded_in": "r2SCAN standard spec section 11 (bmd-compute #120, commits 377bebc and d39eb79)",
        "rule": (
            "Cheap 1-2, MP24 3: steps 1-2 use the USPEX manual's screening settings in PBEsol; step 3 is "
            "exactly MP24's PBEsol pre-relaxation; steps 4-5 are MP24's r2SCAN relaxation and static."
        ),
    },
    {
        "topic": "Custodian's mesh safeguards in a search (Q-D2)",
        "date": "2026-12-27",
        "decided_by": "Lee Burton",
        "recorded_in": "r2SCAN standard spec section 11 (bmd-compute #120, commits 377bebc and d39eb79)",
        "rule": (
            "Reproduce both: the launcher reproduces tet and KspacingMetalHandler, each recorded in the "
            "evidence; tet is reactive (detect VASP's error, rerun, both runs archived). LargeSigmaHandler "
            "is not reproduced."
        ),
    },
    {
        "topic": "Output-only flags and KPAR in the ranking step (Q-D3)",
        "date": "2026-12-27",
        "decided_by": "Lee Burton",
        "recorded_in": "r2SCAN standard spec section 11 (bmd-compute #120, commits 377bebc and d39eb79)",
        "rule": "Drop them: the step-5 ranking drops MP24's output-only flags; KPAR stays 4.",
    },
    {
        "topic": "Custodian's dentet correction in a search (Q-D4)",
        "date": "2026-12-27",
        "decided_by": "Lee Burton",
        "recorded_in": "r2SCAN standard spec section 11 and section 2.7 (bmd-compute #120, commit d39eb79)",
        "rule": (
            "Reproduce Custodian's dentet correction exactly as in custodian 2025.12.14 (a denser KSPACING "
            "first, at most twice for fewer than 50 sites, then Gaussian 0.05), on the same rerun path, "
            "recorded in the evidence."
        ),
    },
)

# KPAR per step (lab decision, 5 Nov 2026; Q-D3 keeps 4 on the ranking step).
# Evidence from POWER (#59):
# - Si8, 6x6x6 mesh (20 irreducible k-points), 48 ranks: KPAR 1 took 12.5 s,
#   KPAR 4 took 5.1 s (job 23367291, one pass).
# - KPAR 4 with fewer k-points than KPAR (Gamma only, NKPTS 1; also 2x2x2 and
#   4x4x4) ran normally and gave the same energy as KPAR 1 (job 23373151).
#   KPAR > NKPTS is therefore safe, but leaves ranks idle.
# Steps 1-3 keep KPAR 1; steps 4-5 carry most of the compute and use KPAR 4.
# These measurements come from Si8 only (PBE, USPEX meshes); a check on a
# gap-dependent r2SCAN mesh is proposed for V0.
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
EARLY_STEP_ENCUT_INCREMENT_EV = 50

# MPI ranks of one relaxation (docs/structure_search.md section 4: 4 x 48 on
# a 192-core node). The INCARs do not contain the rank count, but KPAR and
# NCORE are checked against it.
DEFAULT_RANKS_PER_RELAXATION = 48

# NCORE = 4 is BMD's fixed value (backend/calculations/resources.py), the
# value every ordinary r2SCAN standard job also uses. NPAR is never set
# together with NCORE.


def search_wide_settings(step: int) -> dict[str, Any]:
    """Tags every step sets, whatever its source; they override the step's own values.

    Only KPAR differs between steps. ``ISPIN = 2`` is MP24's own value on
    steps 3-5 and BMD's always-on spin rule; the start moments are written
    per candidate (``MAGMOM``, :func:`per_candidate_record`).
    """

    return {
        "ISPIN": 2,
        "NCORE": DEFAULT_NCORE,
        "KPAR": KPAR_BY_STEP[step],
        "LWAVE": False,
        "LCHARG": False,
    }


# Steps 1-2: exactly the tags of the USPEX 25.0 manual's example INCAR_1 and
# INCAR_2 (section 3.1), with the functional set to PBEsol (Q-D1). "early" is
# replaced by the search's early cutoff.
PBESOL_GGA = "PS"
MANUAL_STEPS: tuple[Mapping[str, Any], ...] = (
    {"PREC": "Low", "ENCUT": "early", "EDIFF": 1e-2, "EDIFFG": 1e-1, "NSW": 65,
     "IBRION": 2, "POTIM": 0.02, "ISIF": 4, "ISMEAR": 1, "SIGMA": 0.10, "GGA": PBESOL_GGA},
    {"PREC": "Normal", "ENCUT": "early", "EDIFF": 1e-3, "EDIFFG": 1e-2, "NSW": 55,
     "IBRION": 1, "POTIM": 0.30, "ISIF": 4, "ISMEAR": 1, "SIGMA": 0.08, "GGA": PBESOL_GGA},
)

# Steps 3-5: the r2SCAN standard's jobs (backend.calculations.r2scan_standard).
MP24_STEP_JOBS: Mapping[int, str] = {3: "pre_relax", 4: "relax", 5: "static"}
# Where each MP24 step's KSPACING comes from: step 3 has no previous job
# (0.22, as MP24's pre-relaxation); steps 4 and 5 take the previous step's
# band gap through the next job's own input set (prev_dir).
KSPACING_STEPS: tuple[int, ...] = (3, 4, 5)
KSPACING_FIRST_STEP_VALUE = 0.22
# The ranking step keeps MP24's tetrahedron method; set and checked, never inherited.
RANKING_ISMEAR = -5
# MP24's output-writing flags the ranking step drops (Q-D3). LELF also forces
# KPAR = 1 in MP24's static.
OUTPUT_ONLY_STATIC_KEYS = frozenset({"NEDOS", "LORBIT", "LVTOT", "LAECHG", "LELF", "LVHAR"})
# Written per candidate by the launch bridge, never in a shared INCAR.
PER_CANDIDATE_KEYS = frozenset({"MAGMOM", "KSPACING"})

# Keys that must never appear in a shared INCAR: pressure belongs in
# INPUT.txt; MAGMOM, NBANDS and KSPACING depend on the candidate (MAGMOM and
# KSPACING are written for each candidate by the launch bridge); NPAR because
# NCORE already sets the band parallelisation; LDAU, LSORBIT, LNONCOLLINEAR
# and IVDW because no step of the MP24 ladder carries DFT+U, SOC or DFT-D3.
FORBIDDEN_KEYS = frozenset({
    "PSTRESS", "MAGMOM", "NBANDS", "NPAR", "KSPACING", "LDAU", "LSORBIT", "LNONCOLLINEAR", "IVDW",
})

# Custodian's corrections the launch bridge reproduces on steps 3-5 (Q-D2,
# Q-D4): VaspErrorHandler restricted to these errors, then
# KspacingMetalHandler, in atomate2's DEFAULT_HANDLERS order.
CORRECTION_STEPS: tuple[int, ...] = (3, 4, 5)
CORRECTED_VASP_ERRORS: tuple[str, ...] = ("tet", "dentet")
CORRECTION_HANDLERS: tuple[str, ...] = (
    "custodian.vasp.handlers.VaspErrorHandler",
    "custodian.vasp.handlers.KspacingMetalHandler",
)
NOT_REPRODUCED_HANDLERS: tuple[str, ...] = (
    "custodian.vasp.handlers.LargeSigmaHandler",
    "every other handler of atomate2's DEFAULT_HANDLERS",
)
KSPACING_CHECK_MODULE = "backend.structure_search.bridge.kspacing_check"
CUSTODIAN_CHECK_MODULE = "backend.structure_search.bridge.custodian_check"

ENCUT_BELOW_ENMAX_CODE = "encut_below_potcar_enmax"
POTCAR_ENMAX_MISMATCH_CODE = "potcar_enmax_differs_from_cutoff_record"
INVALID_CUTOFF_RECORD_CODE = "invalid_plane_wave_cutoff_record"
BMD_STAGE_MISMATCH_CODE = "bmd_stage_inputs_differ_from_search_record"
MP24_START_MOMENTS_CODE = "mp24_start_moments_not_per_element"

STEP_SOURCES = (
    "USPEX manual INCAR_1 (section 3.1), PBEsol",
    "USPEX manual INCAR_2 (section 3.1), PBEsol",
    "MP24 PBEsol pre-relaxation (atomate2 MP24PreRelaxMaker, the r2SCAN standard's job 1)",
    "MP24 r2SCAN relaxation (atomate2 MP24RelaxMaker, the r2SCAN standard's job 2)",
    "MP24 r2SCAN static (atomate2 MP24StaticMaker, the r2SCAN standard's job 3) without its "
    "output-only flags, used for search ranking",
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
    """One relaxation step of the ladder: where it comes from, its shared INCAR and start moments."""

    number: int
    source: str
    settings: Mapping[str, Any]
    start_moments: Mapping[str, float]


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
    """The POTCAR identity and ENMAX record of a search of ``elements``.

    The POTCAR symbols are MP24's (``potcar.bmd_potcar_symbols``) and the
    ENMAX values come from the versioned MP24 metadata
    (``potcar_enmax_PBE_64_mp24.json``), through the same resolver as every
    BMD POTCAR record (``geometry_relaxation.resolve_potcar_record``). The
    search uses it for the early-step cutoff, for the POTCAR identities it
    checks on POWER, and to check that every step's cutoff covers ENMAX;
    steps 3-5 use MP24's fixed ENCUT. Raises that module's validation error
    if the metadata has no ENMAX for a symbol.
    """

    symbols = list(bmd_potcar_symbols(elements).values())
    return resolve_potcar_record(symbols, functional=functional, symbol_set=POTCAR_SYMBOL_SET)


def _require_cutoff_record(record: Any) -> Mapping[str, Any]:
    valid = (
        isinstance(record, Mapping)
        and record.get("schema") == POTCAR_RECORD_SCHEMA
        and record.get("schema_version") == POTCAR_RECORD_SCHEMA_VERSION
        and isinstance(record.get("max_enmax_ev"), (int, float))
        and math.isfinite(float(record["max_enmax_ev"]))
        and float(record["max_enmax_ev"]) > 0
        and isinstance(record.get("potcars"), list)
        and bool(record["potcars"])
        and isinstance(record.get("functional"), str)
        and (record.get("metadata") or {}).get("symbol_set") == POTCAR_SYMBOL_SET
    )
    if not valid:
        raise IncarPolicyError(
            "The structure-search INCARs need the search's resolved POTCAR record "
            f"(MP24 symbols, {POTCAR_RECORD_SCHEMA}/{POTCAR_RECORD_SCHEMA_VERSION}); use search_cutoff_record().",
            code=INVALID_CUTOFF_RECORD_CODE,
        )
    return record


def early_step_encut(max_enmax_ev: float) -> int:
    """``ceil(EARLY_STEP_ENCUT_MULTIPLIER x max ENMAX / 50 eV) x 50 eV``."""

    scaled = Decimal(repr(float(max_enmax_ev))) * Decimal(repr(EARLY_STEP_ENCUT_MULTIPLIER))
    steps = (scaled / Decimal(EARLY_STEP_ENCUT_INCREMENT_EV)).to_integral_value(rounding=ROUND_CEILING)
    return int(steps) * EARLY_STEP_ENCUT_INCREMENT_EV


def ladder_cutoffs(cutoff_record: Mapping[str, Any]) -> dict[str, int]:
    """The two cutoffs of the ladder for one search (eV).

    ``early`` (steps 1-2, from the MP24 POTCARs' ENMAX) and ``mp24``
    (steps 3-5, MP24's fixed ENCUT, ``r2scan_standard.ENCUT_EV``).
    """

    from backend.calculations import r2scan_standard

    record = _require_cutoff_record(cutoff_record)
    return {"early": early_step_encut(record["max_enmax_ev"]), "mp24": int(r2scan_standard.ENCUT_EV)}


def _element_of(symbol: str) -> str:
    return str(symbol).split("_", 1)[0]


def _plain(value):
    # pymatgen returns ENCUT as a float (680.0); INCARs here write whole numbers.
    if isinstance(value, float) and value.is_integer() and abs(value) >= 1:
        return int(value)
    return value


def _placeholder_structure(elements: tuple[str, ...], counts: tuple[int, ...]):
    from pymatgen.core import Lattice, Structure

    species = [element for element, count in zip(elements, counts) for _ in range(count)]
    total = len(species)
    coords = [[i / total] * 3 for i in range(total)]
    return Structure(Lattice.cubic(4.0 * total), species, coords)


def _moments_by_element(magmom, structure, elements: tuple[str, ...]) -> dict[str, float]:
    """MP24's ``MAGMOM`` for the placeholder cell, one value per element.

    Refuses a MAGMOM that differs between atoms of one element: the launch
    bridge writes one value per element for every candidate.
    """

    if magmom is None or len(magmom) != len(structure):
        raise IncarPolicyError(f"MP24's generator wrote MAGMOM {magmom!r} for {len(structure)} atoms.",
                               code=MP24_START_MOMENTS_CODE)
    per_element: dict[str, float] = {}
    for site, value in zip(structure, magmom):
        element = site.specie.symbol
        if per_element.setdefault(element, float(value)) != float(value):
            raise IncarPolicyError(
                f"MP24's generator gives the atoms of {element} different start moments ({magmom!r}); "
                "the launch bridge writes one moment per element.",
                code=MP24_START_MOMENTS_CODE,
            )
    return {element: per_element[element] for element in elements}


def mp24_step_stage(step: int):
    """The r2SCAN standard stage a ladder step 3-5 runs, spin-polarised as every MP24 job."""

    from backend.calculations import r2scan_standard
    from backend.calculations.models import Modifier

    return r2scan_standard.standard_stage(MP24_STEP_JOBS[step], {Modifier.SPIN_POLARIZED})


def mp24_input_set_generator(step: int):
    """The input set generator of an MP24 step, as BMD's ordinary calculations build it.

    ``r2scan_standard.input_set_generator`` with BMD's NCORE; the launch
    bridge's KSPACING check uses the same generator with the previous step as
    ``prev_dir``.
    """

    from backend.calculations import r2scan_standard

    return r2scan_standard.input_set_generator(mp24_step_stage(step), ncore=DEFAULT_NCORE)


@lru_cache(maxsize=64)
def _mp24_step_incars(symbols: tuple[str, ...], counts: tuple[int, ...], metadata_digest: str):
    """MP24's INCAR of steps 3-5 and the start moments, for this composition.

    Built from the MP24 input set generators on a placeholder cell of the
    formula unit (POTCAR.spec mode, no POTCAR file is read). The INCAR keys
    of these sets do not depend on the cell; ``MAGMOM`` (one value per atom)
    and ``KSPACING`` (from the previous job's gap) are taken out and written
    per candidate. ``metadata_digest`` only keys the cache.
    """

    import warnings

    from backend.calculations.potcar_record import input_set_potcar_symbols

    elements = tuple(_element_of(symbol) for symbol in symbols)
    structure = _placeholder_structure(elements, counts)
    incars: dict[int, dict[str, Any]] = {}
    moments: dict[str, float] | None = None
    for step in MP24_STEP_JOBS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            input_set = mp24_input_set_generator(step).get_input_set(structure, potcar_spec=True)
        generated = tuple(input_set_potcar_symbols(input_set))
        if generated != symbols:
            raise IncarPolicyError(
                f"MP24's generator selected POTCARs {list(generated)}, but the search's POTCAR record "
                f"has {list(symbols)}.",
                code=BMD_STAGE_MISMATCH_CODE,
            )
        incar = {key: _plain(value) for key, value in dict(input_set.incar).items()}
        step_moments = _moments_by_element(incar.pop("MAGMOM", None), structure, elements)
        if moments is not None and step_moments != moments:
            raise IncarPolicyError("MP24's jobs give this composition different start moments.",
                                   code=MP24_START_MOMENTS_CODE)
        moments = step_moments
        incar.pop("KSPACING", None)
        incars[step] = incar
    return incars, moments


def mp24_step_incars(cutoff_record: Mapping[str, Any], *, counts: Iterable[int] | None = None):
    """``({3: INCAR, 4: INCAR, 5: INCAR}, start moments per element)`` from MP24's generators.

    ``counts`` are the atoms of each element in one formula unit, in the
    record's element order (default: one of each). The INCARs are MP24's
    without ``MAGMOM`` and ``KSPACING`` and without the search-wide tags.
    """

    record = _require_cutoff_record(cutoff_record)
    symbols = tuple(str(row["symbol"]) for row in record["potcars"])
    counts = tuple(int(n) for n in counts) if counts is not None else (1,) * len(symbols)
    if len(counts) != len(symbols) or any(n < 1 for n in counts):
        raise ValueError(f"counts {counts} do not match the elements of the POTCAR record")
    digest = str((record.get("metadata") or {}).get("digest", ""))
    incars, moments = _mp24_step_incars(symbols, counts, digest)
    return {step: dict(incar) for step, incar in incars.items()}, dict(moments)


def _sorted(settings: Mapping[str, Any]) -> dict[str, Any]:
    return {key: settings[key] for key in sorted(settings)}


def incar_ladder(
    cutoff_record: Mapping[str, Any],
    ranks: int = DEFAULT_RANKS_PER_RELAXATION,
    *,
    counts: Iterable[int] | None = None,
) -> tuple[LadderStep, ...]:
    """The five-step INCAR ladder for one search (see the module docstring).

    ``cutoff_record`` is the search's POTCAR record
    (:func:`search_cutoff_record`); ``counts`` the atoms per element of one
    formula unit. ``ranks`` is the MPI rank count of one relaxation; it does
    not change the INCARs and only checks that every step's KPAR and NCORE
    are valid for it.
    """

    for step in range(1, NUM_STEPS + 1):
        wide = search_wide_settings(step)
        validate_parallel_tags(wide["KPAR"], wide["NCORE"], ranks)
    cutoffs = ladder_cutoffs(cutoff_record)
    mp24, moments = mp24_step_incars(cutoff_record, counts=counts)

    rows: list[dict[str, Any]] = []
    for step in MANUAL_STEPS:
        rows.append({key: (cutoffs[value] if key == "ENCUT" else value) for key, value in step.items()})
    for step, incar in sorted(mp24.items()):
        if int(incar.get("ENCUT", -1)) != cutoffs["mp24"]:
            raise IncarPolicyError(
                f"MP24's generator wrote ENCUT {incar.get('ENCUT')} eV for step {step}, not "
                f"{cutoffs['mp24']} eV.",
                code=BMD_STAGE_MISMATCH_CODE,
            )
        if step == NUM_STEPS:
            # bmd-criterion: none - input validation or input generation before any VASP run; judges no result
            incar = {key: value for key, value in incar.items() if key not in OUTPUT_ONLY_STATIC_KEYS}
        rows.append(_sorted(incar))

    steps = []
    for index, (source, settings) in enumerate(zip(STEP_SOURCES, rows), start=1):
        wide = search_wide_settings(index)
        merged = {key: value for key, value in settings.items() if key not in wide}
        merged.update(wide)
        steps.append(LadderStep(number=index, source=source, settings=merged, start_moments=dict(moments)))
    if steps[-1].settings.get("ISMEAR") != RANKING_ISMEAR:
        raise IncarPolicyError(
            f"Step {NUM_STEPS} must use the tetrahedron method (ISMEAR = {RANKING_ISMEAR}), "
            f"not ISMEAR = {steps[-1].settings.get('ISMEAR')}.",
            code=BMD_STAGE_MISMATCH_CODE,
        )
    return tuple(steps)


def require_spec_matches_ladder(spec) -> None:
    """Check that a search gives one KresolStart value per ladder step.

    USPEX needs one value per step. Steps 1-2 use the value for their mesh;
    on steps 3-5 the launch bridge sets USPEX's KPOINTS file aside and writes
    ``KSPACING`` (:func:`per_candidate_record`), so their values do not reach
    VASP.
    """

    kresol = tuple(spec.kresol_start)
    # bmd-criterion: none - input validation or input generation before any VASP run; judges no result
    if len(kresol) != NUM_STEPS:
        raise IncarPolicyError(
            f"The search has {len(kresol)} relaxation step(s) (KresolStart values) "
            f"but the BMD INCAR ladder has {NUM_STEPS}.",
            code="step_count_mismatch",
            suggestion=f"Give exactly {NUM_STEPS} KresolStart values, one per step.",
            steps=len(kresol),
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
    this always holds (the largest MP24 ENMAX is 499 eV, below MP24's
    680 eV); the check is a safety net. A failing search is refused with
    code ``ENCUT_BELOW_ENMAX_CODE``; the cutoff is never raised here.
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
    """Check the copied POTCARs against the ENMAX values of the search's POTCAR record.

    ``potcar_records`` come from ``potcar.write_specific_potcars`` (ENMAX read
    from the files VASP will use); ``cutoff_record`` from
    :func:`search_cutoff_record` (ENMAX from the versioned metadata). They
    must name the same POTCAR symbols with the same ENMAX, otherwise the
    early cutoff was computed for different POTCARs and the search is refused.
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


def render_incar(settings: Mapping[str, Any]) -> str:
    """INCAR text with one ``KEY = value`` line per setting, in the given order."""

    forbidden = sorted(FORBIDDEN_KEYS & set(settings))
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
        f"INCAR_{step.number}": render_incar(step.settings)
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


def correction_policy_record() -> dict[str, Any]:
    """Which of Custodian's corrections the launch bridge reproduces (Q-D2, Q-D4)."""

    from atomate2 import SETTINGS

    return {
        "steps": list(CORRECTION_STEPS),
        "handlers": list(CORRECTION_HANDLERS),
        "vasp_errors": list(CORRECTED_VASP_ERRORS),
        "handler_source": "backend.calculations.custodian_policy.bmd_custodian_handlers (Custodian policy 2), "
                          "filtered: Custodian's own handler objects are called, never retyped",
        "max_corrections": int(SETTINGS.VASP_CUSTODIAN_MAX_ERRORS),
        "checked_by": CUSTODIAN_CHECK_MODULE,
        "when": "after the step's VASP run, on its CalcFold and its own output log; every firing handler is "
                "corrected in one pass, then the step reruns in the same CalcFold (as Custodian._do_check)",
        "not_reproduced": list(NOT_REPRODUCED_HANDLERS),
        "difference_from_custodian": "Custodian stops a run when the DENTET warning appears; the bridge sees it "
                                     "when VASP ends. The corrected settings are the same; one run's time is lost.",
    }


def kspacing_policy_record() -> dict[str, Any]:
    """Where each MP24 step's KSPACING comes from (the launch bridge writes it per candidate)."""

    return {
        "steps": {
            str(step): (
                {"source": "first job, no previous gap", "value": KSPACING_FIRST_STEP_VALUE}
                if step == KSPACING_STEPS[0]
                else {"source": "previous step's band gap", "from_step": step - 1,
                      "rule": "MP24RelaxSet.kspacing_update through this step's MP24 input set with "
                              "prev_dir = the CalcFold of the previous step (as atomate2 between jobs)"}
            )
            for step in KSPACING_STEPS
        },
        "checked_by": KSPACING_CHECK_MODULE,
        "kpoints_file": "USPEX's KPOINTS is set aside (renamed) before VASP starts, because VASP reads a "
                        "KPOINTS file in preference to KSPACING",
        # Q5 (Lee Burton, 28 Dec 2026); up to v1.11.0 (feb3628): "the step is refused (status
        # 126); no default mesh is used".
        "on_missing_gap": (f"the gap check did not complete: the step runs at {KSPACING_FIRST_STEP_VALUE}, "
                           "MP24's mesh without a previous gap, and the fallback is recorded"),
    }


def per_candidate_record(cutoff_record: Mapping[str, Any], *, counts: Iterable[int] | None = None) -> dict[str, Any]:
    """What the launch bridge adds to each candidate's INCAR, and the corrections it reproduces.

    ``start_moments``: MP24's start moment of each element, written as
    ``MAGMOM`` for each of the candidate's atoms on every step.
    """

    _, moments = mp24_step_incars(cutoff_record, counts=counts)
    return {
        "start_moments": {str(step): dict(moments) for step in range(1, NUM_STEPS + 1)},
        "start_moments_source": "pymatgen PBE64Base MAGMOM table, through MP24's input sets",
        "kspacing": kspacing_policy_record(),
        "corrections": correction_policy_record(),
    }


def incar_policy_record(
    cutoff_record: Mapping[str, Any],
    ranks: int = DEFAULT_RANKS_PER_RELAXATION,
    *,
    counts: Iterable[int] | None = None,
) -> dict[str, Any]:
    """JSON-safe record of one search's ladder, for provenance.

    ``potcar_record`` is the search's POTCAR record unchanged.
    ``mp24_steps`` names the r2SCAN standard job each of steps 3-5 runs and
    which search-wide tags the search adds to or changes in that job's
    INCAR. ``energy_grade`` and ``equivalent_to_bmd_adaptive_relaxation`` mark
    every energy of the ladder as search-grade; ``step_validity`` is the
    lab's validity policy. ``per_candidate`` is :func:`per_candidate_record`.
    """

    from backend.calculations import r2scan_standard

    ladder = incar_ladder(cutoff_record, ranks, counts=counts)
    mp24, _ = mp24_step_incars(cutoff_record, counts=counts)
    mp24_steps = []
    for step, job in MP24_STEP_JOBS.items():
        own = mp24[step]
        shared = ladder[step - 1].settings
        mp24_steps.append({
            "step": step,
            "job": job,
            "maker": r2scan_standard.ATOMATE2_MAKERS[job],
            "search_wide_changes": {key: value for key, value in shared.items() if own.get(key, object()) != value},
            "dropped": sorted(set(own) - set(shared)),
        })
    return {
        "policy_id": INCAR_POLICY_ID,
        "policy_version": INCAR_POLICY_VERSION,
        "lab_decisions": [dict(decision) for decision in LAB_DECISIONS],
        "ranks_per_relaxation": ranks,
        "potcar_record": dict(_require_cutoff_record(cutoff_record)),
        "cutoffs": ladder_cutoffs(cutoff_record),
        "energy_grade": SEARCH_ENERGY_GRADE,
        "equivalent_to_bmd_adaptive_relaxation": EQUIVALENT_TO_BMD_ADAPTIVE_RELAXATION,
        "standard": r2scan_standard.protocol_payload(),
        "mp24_steps": mp24_steps,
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
        "treatments": {
            "dft_u": False,
            "dispersion": False,
            "spin_orbit": "finalists only (lab decision of 16 Dec 2026)",
            "spin": "ISPIN 2 on every step, MP24's start moments",
        },
        "values_needing_lab_decision": dict(VALUES_NEEDING_LAB_DECISION),
        "per_candidate": per_candidate_record(cutoff_record, counts=counts),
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
    "BMD_STAGE_MISMATCH_CODE",
    "CORRECTED_VASP_ERRORS",
    "CORRECTION_HANDLERS",
    "CORRECTION_STEPS",
    "CUSTODIAN_CHECK_MODULE",
    "DEFAULT_RANKS_PER_RELAXATION",
    "EARLY_STEP_ENCUT_INCREMENT_EV",
    "EARLY_STEP_ENCUT_MULTIPLIER",
    "ENCUT_BELOW_ENMAX_CODE",
    "EQUIVALENT_TO_BMD_ADAPTIVE_RELAXATION",
    "FORBIDDEN_KEYS",
    "INCAR_POLICY_ID",
    "INCAR_POLICY_VERSION",
    "INVALID_CUTOFF_RECORD_CODE",
    "IncarPolicyError",
    "KPAR_BY_STEP",
    "KSPACING_CHECK_MODULE",
    "KSPACING_FIRST_STEP_VALUE",
    "KSPACING_STEPS",
    "LAB_DECISIONS",
    "LadderStep",
    "MANUAL_STEPS",
    "MP24_START_MOMENTS_CODE",
    "MP24_STEP_JOBS",
    "NOT_REPRODUCED_HANDLERS",
    "NUM_STEPS",
    "OUTPUT_ONLY_STATIC_KEYS",
    "PER_CANDIDATE_KEYS",
    "POTCAR_ENMAX_MISMATCH_CODE",
    "RANKING_ISMEAR",
    "SEARCH_ENERGY_GRADE",
    "STEP_ROLES",
    "STEP_SOURCES",
    "STEP_VALIDITY",
    "STEP_VALIDITY_ENFORCED",
    "STEP_VALIDITY_ENFORCED_BY",
    "STEP_VALIDITY_VERIFIED_ON_POWER",
    "VALUES_NEEDING_LAB_DECISION",
    "correction_policy_record",
    "early_step_encut",
    "incar_ladder",
    "incar_policy_record",
    "incar_texts",
    "kspacing_policy_record",
    "ladder_cutoffs",
    "mp24_input_set_generator",
    "mp24_step_incars",
    "mp24_step_stage",
    "per_candidate_record",
    "render_incar",
    "require_encut_covers_enmax",
    "require_potcars_match_cutoff_record",
    "require_spec_matches_ladder",
    "search_cutoff_record",
    "search_wide_settings",
    "validate_parallel_tags",
    "write_incar_files",
]
