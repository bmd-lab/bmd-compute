"""The BMD r2SCAN standard: atomate2's MP24 r2SCAN workflow, unmodified.

r2SCAN spec section 2.3 (amended 27 Dec 2026, signed by Lee Burton): the
standard is atomate2 0.1.5 ``MP24DoubleRelaxStaticMaker`` on pymatgen's
``MP24RelaxSet`` / ``MP24StaticSet``. It runs three jobs:

1. ``MP24PreRelaxMaker``: a PBEsol relaxation, which writes ``WAVECAR``;
2. ``MP24RelaxMaker``: an r2SCAN relaxation, copying ``WAVECAR`` and
   ``CHGCAR`` from job 1;
3. ``MP24StaticMaker``: an r2SCAN static, copying ``WAVECAR`` and ``CHGCAR``
   from job 2.

Each job's ``KSPACING`` comes from the previous job's band gap, through the
MP24 input set's own ``kspacing_update`` (pymatgen ``MP24RelaxSet``: 0.22
below ``bandgap_tol``, rising to 0.44 at a 4.5 eV gap and to 0.5 above it;
``auto_kspacing``, which caps at 0.44, is only pymatgen's fallback for sets
without such a rule): 0.22 for job 1, which has no previous job. The
``kspacing`` texts of the payloads below still say ``auto_kspacing``; they
are part of the plan digests of ordinary runs, so correcting them is left
to a change Lee approves.

In a BMD plan these are three stages marked with the stage option
``r2scan_standard`` (job ``pre_relax``, ``relax`` or ``static``). This module
builds each job from atomate2's own maker class and its own default input
set. What BMD changes, and nothing else:

* the job name (BMD's stage directory) and ``stop_children_kwargs`` (BMD's
  failure rule, :func:`custodian_policy.unsuccessful_stage_stop_children_kwargs`);
* Custodian's handlers: atomate2's defaults without ``FrozenJobErrorHandler``
  (Custodian policy 2, spec section 4.5);
* ``NCORE`` from the execution resources;
* BMD's spin and spin-orbit treatment (spec section 4.3, unchanged): ``ISPIN``
  from the always-on spin rule, and the SOC tags on a SOC static.

No ENCUT rule, no cutoff record and no geometry-convergence controller is
attached (spec section 2.7).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.calculations.models import Modifier, StageSpec, StageType, Theory

PROTOCOL_ID = "bmd_compute.r2scan_standard"
PROTOCOL_VERSION = 1
OPTION_KEY = "r2scan_standard"

PRE_RELAX = "pre_relax"
RELAX = "relax"
STATIC = "static"
JOBS = (PRE_RELAX, RELAX, STATIC)

# Stage type and theory of each job; a marked stage must match exactly.
JOB_STAGES = {
    PRE_RELAX: (StageType.RELAX, Theory.PBESOL),
    RELAX: (StageType.RELAX, Theory.R2SCAN),
    STATIC: (StageType.STATIC, Theory.R2SCAN),
}

# Files each job copies from the previous one, as atomate2's own MP24 flow
# (``MP24DoubleRelaxMaker.relax_maker2`` and
# ``MP24DoubleRelaxStaticMaker.static_maker``).
COPIED_FILES = {
    PRE_RELAX: (),
    RELAX: ("WAVECAR", "CHGCAR"),
    STATIC: ("WAVECAR", "CHGCAR"),
}

# A spin-orbit stage (vasp_ncl) copies no WAVECAR: the previous job's
# collinear wavefunctions cannot be read by vasp_ncl, so Custodian raised
# "coef", deleted WAVECAR and VASP restarted from scratch (V0 S2 Au, job
# 24743064). CHGCAR is still copied. Run plumbing, not a method setting.
SOC_STAGE_EXCLUDED_COPIES = ("WAVECAR",)


def copied_files(stage: StageSpec) -> tuple[str, ...]:
    """The files a standard job copies from the previous one, for this stage."""

    files = COPIED_FILES[_require_job(stage)]
    if Modifier.SOC in stage.modifiers:
        # bmd-criterion: none - run plumbing (which files a job copies) before any VASP run; judges no result
        files = tuple(name for name in files if name not in SOC_STAGE_EXCLUDED_COPIES)
    return files


ATOMATE2_MAKERS = {
    PRE_RELAX: "atomate2.vasp.jobs.mp.MP24PreRelaxMaker",
    RELAX: "atomate2.vasp.jobs.mp.MP24RelaxMaker",
    STATIC: "atomate2.vasp.jobs.mp.MP24StaticMaker",
}

ENCUT_EV = 680  # MP24RelaxSet.yaml; recorded for the reader, never set by BMD.

# BMD's SOC tags (``workflows.apply_modifier_incar_settings``), unchanged
# treatment (spec section 4.3). ``LELF`` and ``ISPIN`` are removed under SOC,
# as on every BMD SOC stage; the MAGMOM vectors are added by the caller.
_SOC_TAGS = ("LSORBIT", "LNONCOLLINEAR", "ISYM", "SAXIS", "GGA_COMPAT", "LELF", "ISPIN")
KSPACING_UNKNOWN_GAP = 0.22  # MP24's kspacing_update for a metal or an unknown gap.


def job_option(job: str) -> dict[str, Any]:
    """Stage options marking ``job`` of the r2SCAN standard."""

    if job not in JOBS:
        raise ValueError(f"Unknown r2SCAN standard job {job!r}.")
    return {OPTION_KEY: {"protocol": PROTOCOL_ID, "version": PROTOCOL_VERSION, "job": job}}


def standard_stage(job: str, modifiers=()) -> StageSpec:
    stage_type, theory = JOB_STAGES[job]
    return StageSpec(stage_type, theory, frozenset(modifiers), options=job_option(job))


def relaxation_stages(modifiers=()) -> list[StageSpec]:
    """The PBEsol pre-relaxation and the r2SCAN relaxation (``MP24DoubleRelaxMaker``)."""

    return [standard_stage(PRE_RELAX, modifiers), standard_stage(RELAX, modifiers)]


def standard_stages(modifiers=()) -> list[StageSpec]:
    """All three jobs of ``MP24DoubleRelaxStaticMaker``."""

    return [*relaxation_stages(modifiers), standard_stage(STATIC, modifiers)]


def stage_job(stage: StageSpec) -> str | None:
    """The r2SCAN standard job a stage is marked with, or None."""

    value = dict(stage.options or {}).get(OPTION_KEY)
    if not isinstance(value, Mapping):
        return None
    job = value.get("job")
    return job if job in JOBS else None


# Jobs a stage builds without the marker: r2SCAN is offered only as the
# standard's own jobs. The PBEsol pre-relaxation is not among them: since the
# PBEsol amendment (r2SCAN spec section 13.5) PBEsol is also the functional
# of the declared exceptions, so only the ``r2scan_standard`` marker makes a
# PBEsol relaxation ``MP24PreRelaxMaker``.
_IMPLICIT_JOBS = (RELAX, STATIC)


def implicit_job(stage: StageSpec) -> str | None:
    """The job of the r2SCAN standard a stage builds, or None.

    A marked stage builds its marked job. An unmarked (Custom) r2SCAN
    relaxation builds ``MP24RelaxMaker`` and an unmarked r2SCAN static
    ``MP24StaticMaker``. An unmarked PBEsol stage is never a standard job:
    it is a PBEsol exception stage (phonons, Custom DOS and band structure).
    """

    marked = stage_job(stage)
    if marked is not None:
        return marked
    for job in _IMPLICIT_JOBS:
        stage_type, theory = JOB_STAGES[job]
        if stage.stage_type is stage_type and stage.theory is theory:
            return job
    return None


def is_pre_relax_position(stages, index: int) -> bool:
    """Whether stage ``index`` has the shape of the standard's PBEsol pre-relax.

    ``MP24DoubleRelaxMaker``'s shape: a PBEsol relaxation directly followed by
    an r2SCAN relaxation. A Custom workflow of that shape builds the standard's
    pre-relax, as it did before the PBEsol amendment (r2SCAN spec section
    13.5); the marker is added by :func:`mark_custom_pre_relaxations`.
    """

    stages = list(stages)
    if index + 1 >= len(stages):
        return False
    stage, following = stages[index], stages[index + 1]
    return (
        stage.stage_type is StageType.RELAX
        and stage.theory is Theory.PBESOL
        and following.stage_type is StageType.RELAX
        and following.theory is Theory.R2SCAN
    )


def mark_custom_pre_relaxations(stages) -> list[StageSpec]:
    """Stages with the pre-relax marker on every PBEsol relax in the pre-relax position.

    A client never supplies the marker (it is not a user stage option); the
    position alone decides, so a Custom PBEsol relaxation anywhere else stays
    a PBEsol exception stage.
    """

    stages = list(stages)
    marked = []
    for index, stage in enumerate(stages):
        if stage_job(stage) is None and is_pre_relax_position(stages, index):
            options = {**dict(stage.options or {}), **job_option(PRE_RELAX)}
            stage = StageSpec(stage.stage_type, stage.theory, stage.modifiers, label=stage.label, options=options)
        marked.append(stage)
    return marked


def validate_stage_option(stage: StageSpec) -> None:
    """Refuse a malformed ``r2scan_standard`` option or one on the wrong stage."""

    options = dict(stage.options or {})
    if OPTION_KEY not in options:
        return
    from backend.calculations.registry import CalculationValidationError

    value = options[OPTION_KEY]
    expected_keys = {"protocol", "version", "job"}
    if (
        not isinstance(value, Mapping)
        or set(value) != expected_keys
        or value.get("protocol") != PROTOCOL_ID
        or value.get("version") != PROTOCOL_VERSION
        or value.get("job") not in JOBS
    ):
        raise CalculationValidationError(
            "The r2SCAN standard marker on this stage is not recognised.",
            suggestion="Choose the Desired Output again, or remove the marker from the Custom stage.",
            diagnostic={"code": "r2scan_standard_option_invalid", "option": OPTION_KEY},
        )
    stage_type, theory = JOB_STAGES[value["job"]]
    if stage.stage_type is not stage_type or stage.theory is not theory:
        raise CalculationValidationError(
            f"The r2SCAN standard's {value['job'].replace('_', '-')} job is a "
            f"{theory.value} {stage_type.value} stage.",
            suggestion="Choose the Desired Output again.",
            diagnostic={
                "code": "r2scan_standard_stage_mismatch",
                "job": value["job"],
                "stage_type": stage.stage_type.value,
                "theory": stage.theory.value,
            },
        )


def custodian_run_vasp_kwargs(run_vasp_kwargs=None) -> dict:
    """atomate2's default handlers, ``FrozenJobErrorHandler`` excluded (Custodian policy 2)."""

    from backend.calculations.custodian_policy import bmd_custodian_handlers

    kwargs = dict(run_vasp_kwargs or {})
    kwargs["handlers"] = bmd_custodian_handlers()
    return kwargs


def bmd_incar_overlay(stage: StageSpec, *, ncore: int | None, magmom_structure=None) -> dict[str, Any]:
    """The only INCAR values BMD adds to an MP24 job.

    ``ISPIN`` follows BMD's spin rule (MP24 itself sets 2, and BMD's always-on
    rule gives 2 for every standard plan); a SOC static gets BMD's SOC tags
    (unchanged treatment, spec section 4.3); ``NCORE`` comes from resources.
    """

    # Built here rather than through ``workflows.apply_modifier_incar_settings``:
    # that helper also removes the DFT+U tags, among them LMAXMIX, which would
    # delete MP24's own LMAXMIX = 6.
    settings: dict[str, Any] = {}
    if Modifier.SOC in stage.modifiers:
        from backend.workflows import (
            apply_modifier_incar_settings,
            apply_soc_magmom_settings,
            soc_initial_moments_are_magnetic,
        )

        soc = apply_modifier_incar_settings({}, modifiers={Modifier.SOC})
        settings.update({key: soc[key] for key in _SOC_TAGS})
        if magmom_structure is not None:
            # BMD's SOC starting moments (unchanged treatment): vectors along
            # SAXIS from the input structure's moments.
            settings = apply_soc_magmom_settings(
                settings,
                structure=magmom_structure,
                magnetic=soc_initial_moments_are_magnetic(stage.modifiers, structure=magmom_structure),
            )
    else:
        settings["ISPIN"] = 2 if Modifier.SPIN_POLARIZED in stage.modifiers else 1
    if ncore is not None:
        settings["NCORE"] = int(ncore)
    return settings


def build_maker(
    stage: StageSpec,
    *,
    name: str,
    ncore: int | None,
    run_vasp_kwargs=None,
    magmom_structure=None,
):
    """atomate2's maker for this stage's job, with BMD's allowed changes only."""

    from backend.calculations.custodian_policy import unsuccessful_stage_stop_children_kwargs

    job = _require_job(stage)
    maker_class = _maker_class(job)
    generator = input_set_generator(stage, ncore=ncore, magmom_structure=magmom_structure)
    kwargs = {
        "name": name,
        "input_set_generator": generator,
        "stop_children_kwargs": unsuccessful_stage_stop_children_kwargs(),
        "run_vasp_kwargs": custodian_run_vasp_kwargs(run_vasp_kwargs),
    }
    if copied_files(stage):
        kwargs["copy_vasp_kwargs"] = {"additional_vasp_files": copied_files(stage)}
    return maker_class(**kwargs)


def _require_job(stage: StageSpec) -> str:
    job = implicit_job(stage)
    if job is None:
        raise ValueError(f"{stage.theory.value} {stage.stage_type.value} is not a job of the r2SCAN standard.")
    return job


def _maker_class(job: str):
    from atomate2.vasp.jobs.mp import MP24PreRelaxMaker, MP24RelaxMaker, MP24StaticMaker

    return {PRE_RELAX: MP24PreRelaxMaker, RELAX: MP24RelaxMaker, STATIC: MP24StaticMaker}[job]


def input_set_generator(stage: StageSpec, *, ncore: int | None, magmom_structure=None):
    """The input set generator of atomate2's maker for this job, with BMD's overlay.

    Used both to run the job and to preview its inputs, so the two cannot differ.
    """

    job = _require_job(stage)
    generator = _maker_class(job)().input_set_generator
    # Keep atomate2's own user settings (LWAVE; LELF and KPAR in the static)
    # and add BMD's, without replacing the set.
    user_incar = dict(generator.user_incar_settings or {})
    user_incar.update(bmd_incar_overlay(stage, ncore=ncore, magmom_structure=magmom_structure))
    generator.user_incar_settings = user_incar
    from backend.calculations import validation_plans

    factor = validation_plans.stage_factor(stage)
    # bmd-criterion: none - builds a Machine API validation plan's input (KSPACING scaled, "not the BMD standard") before any VASP run; judges no result
    if factor is not None:
        # r2SCAN spec PR 8: a validation plan only; every BMD-standard plan keeps MP24's set.
        generator = validation_plans.scaled_generator(generator, factor)
    return generator


def protocol_payload() -> dict[str, Any]:
    """What the plan records about the standard."""

    return {
        "protocol": PROTOCOL_ID,
        "version": PROTOCOL_VERSION,
        "source": "atomate2 MP24DoubleRelaxStaticMaker, unmodified",
        "makers": dict(ATOMATE2_MAKERS),
        "copied_files": {job: list(files) for job, files in COPIED_FILES.items()},
        "encut_ev": ENCUT_EV,
        "kspacing": (
            "auto_kspacing from the previous job's band gap; "
            f"{KSPACING_UNKNOWN_GAP} for the first job, a metal or an unknown gap"
        ),
        "bmd_changes": [
            "job name and stop rule",
            "Custodian handlers: atomate2 defaults without FrozenJobErrorHandler",
            "NCORE from the execution resources",
            "BMD spin and spin-orbit treatment",
            "no WAVECAR copied into a spin-orbit (vasp_ncl) job",
        ],
    }


def stage_payload(stage: StageSpec) -> dict[str, Any] | None:
    job = implicit_job(stage)
    if job is None:
        return None
    return {
        "protocol": PROTOCOL_ID,
        "version": PROTOCOL_VERSION,
        "job": job,
        "maker": ATOMATE2_MAKERS[job],
        "copies_from_previous": list(copied_files(stage)),
        "kspacing": (
            f"{KSPACING_UNKNOWN_GAP} (no previous job)"
            if job == PRE_RELAX
            else "set at run time from the previous job's band gap (auto_kspacing)"
        ),
        "spin_orbit": Modifier.SOC in stage.modifiers,
    }


__all__ = [
    "ATOMATE2_MAKERS",
    "COPIED_FILES",
    "SOC_STAGE_EXCLUDED_COPIES",
    "copied_files",
    "ENCUT_EV",
    "JOBS",
    "JOB_STAGES",
    "OPTION_KEY",
    "PRE_RELAX",
    "PROTOCOL_ID",
    "PROTOCOL_VERSION",
    "RELAX",
    "STATIC",
    "build_maker",
    "custodian_run_vasp_kwargs",
    "implicit_job",
    "is_pre_relax_position",
    "mark_custom_pre_relaxations",
    "input_set_generator",
    "job_option",
    "protocol_payload",
    "relaxation_stages",
    "stage_job",
    "stage_payload",
    "standard_stage",
    "standard_stages",
    "validate_stage_option",
]
