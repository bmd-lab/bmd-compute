"""Validation-only plans: the r2SCAN standard with MP24's KSPACING scaled (r2SCAN spec PR 8).

A V0 tool (spec section 7, "V0 Au/Cu mesh check"): Relaxed Energy with every
job's KSPACING multiplied by a fixed factor, to see how the relaxed lattice
parameter and the static energy move across a change in mesh density. Such a
plan is **not the BMD standard**. It is requested only through the Machine API
(never offered on the website), its stages carry the ``validation`` option,
its plan and results say "not the BMD standard", and a phase diagram refuses
it as a source. These are provenance labels, not result criteria: VASP's
results are read and returned as for any run.

Factors: 0.9 only (KSPACING 10 % smaller, a denser mesh); the check compares
it with the standard's 0.22. No coarser factor is offered: for a metal MP24
gives KSPACING 0.22, and the standard's Custodian ``KspacingMetalHandler``
reruns any zero-gap run coarser than 0.22 at 0.22 (custodian
``vasp/handlers.py``). The handler stays on everywhere, validation plans
included, so a metal's mesh is never coarser than 0.22 (Lee Burton, 1 Jan
2027: "so dont let it be coarser than that ever then, not just for
validation", for metals). Insulators keep MP24's gap-dependent KSPACING.

The scaling multiplies MP24's own ``kspacing_update`` (0.22 for the first job,
a metal or an unknown gap; the band-gap interpolation otherwise). MP24's sets
let a later job inherit the previous job's KSPACING, which is then already
scaled, so every job runs at MP24's value times the factor.
"""

from __future__ import annotations

from dataclasses import fields, replace
from typing import Any, Mapping

OPTION_KEY = "validation"
POLICY_ID = "bmd_compute.validation_kspacing"
POLICY_VERSION = 1
LABEL = "not the BMD standard"
KSPACING_FACTORS = (0.9,)
RECIPE = "relaxed_energy"


def option(kspacing_factor: float) -> dict[str, Any]:
    return {
        OPTION_KEY: {
            "policy": POLICY_ID,
            "version": POLICY_VERSION,
            "kspacing_factor": kspacing_factor,
            "label": LABEL,
        }
    }


def stage_factor(stage) -> float | None:
    """The KSPACING factor of a validation stage, or None for every other stage."""

    value = dict(getattr(stage, "options", None) or {}).get(OPTION_KEY)
    return value.get("kspacing_factor") if isinstance(value, Mapping) else None


def workflow_record(workflow) -> dict[str, Any] | None:
    """The plan's validation record, or None for a BMD-standard plan."""

    stages = list(getattr(workflow, "stages", ()) or ())
    values = [dict(stage.options or {}).get(OPTION_KEY) for stage in stages]
    # bmd-criterion: none - provenance label ("not the BMD standard") of a plan, read before or after VASP; judges no result
    if not any(values):
        return None
    return dict(values[0])


def spec_record(submission_spec) -> dict[str, Any] | None:
    """The validation record of a recorded run (its stages' option), or None."""

    flow_spec = (submission_spec or {}).get("flow_spec") if isinstance(submission_spec, Mapping) else None
    stages = ((flow_spec or {}).get("workflow_spec") or {}).get("stages") if isinstance(flow_spec, Mapping) else None
    for stage in stages or ():
        value = (stage.get("options") or {}).get(OPTION_KEY) if isinstance(stage, Mapping) else None
        # bmd-criterion: none - provenance label ("not the BMD standard") of a recorded plan; judges no result
        if isinstance(value, Mapping):
            return dict(value)
    return None


def apply(workflow, kspacing_factor: float):
    """``workflow`` (Relaxed Energy, the r2SCAN standard) as a validation plan."""

    from backend.calculations import r2scan_standard
    from backend.calculations.models import WorkflowSpec
    from backend.calculations.registry import CalculationValidationError

    # bmd-criterion: none - refuses a request before any VASP run; judges no result
    if isinstance(kspacing_factor, (int, float)) and kspacing_factor > 1:
        raise CalculationValidationError(
            "A coarser KSPACING is not offered: the standard's Custodian handler (KspacingMetalHandler) reruns "
            "a metal coarser than 0.22 1/A at 0.22, so a metal's mesh is never coarser than the standard's "
            "(Lee Burton, 1 Jan 2027).",
            suggestion=f"Use one of {', '.join(str(f) for f in KSPACING_FACTORS)}.",
            diagnostic={"code": "validation_factor_unsupported"},
        )
    # bmd-criterion: none - refuses a request before any VASP run; judges no result
    if kspacing_factor not in KSPACING_FACTORS:
        raise CalculationValidationError(
            "This KSPACING factor is not offered for validation plans.",
            suggestion=f"Use one of {', '.join(str(f) for f in KSPACING_FACTORS)}.",
            diagnostic={"code": "validation_factor_unsupported"},
        )
    stages = list(workflow.stages)
    # bmd-criterion: none - refuses a request before any VASP run; judges no result
    if workflow.recipe != RECIPE or any(r2scan_standard.stage_job(stage) is None for stage in stages):
        raise CalculationValidationError(
            "Validation plans are offered for Relaxed Energy only.",
            suggestion="Request the Relaxed Energy Desired Output with the validation field.",
            diagnostic={"code": "validation_requires_relaxed_energy"},
        )
    return WorkflowSpec(
        [replace(stage, options={**dict(stage.options or {}), **option(kspacing_factor)}) for stage in stages],
        label=workflow.label,
        recipe=workflow.recipe,
    )


def validate_stage_option(stage) -> None:
    """Refuse a malformed ``validation`` option or one off the r2SCAN standard."""

    options = dict(stage.options or {})
    if OPTION_KEY not in options:
        return
    from backend.calculations import r2scan_standard
    from backend.calculations.registry import CalculationValidationError

    value = options[OPTION_KEY]
    # bmd-criterion: none - refuses a malformed plan before any VASP run; judges no result
    if (
        not isinstance(value, Mapping)
        or set(value) != {"policy", "version", "kspacing_factor", "label"}
        or value.get("policy") != POLICY_ID
        or value.get("version") != POLICY_VERSION
        or value.get("kspacing_factor") not in KSPACING_FACTORS
        or value.get("label") != LABEL
        or r2scan_standard.stage_job(stage) is None
    ):
        raise CalculationValidationError(
            "The validation marker on this stage is not recognised.",
            suggestion="Request the validation plan again through the Machine API.",
            diagnostic={"code": "validation_option_invalid", "option": OPTION_KEY},
        )


def scaled_generator(generator, kspacing_factor: float):
    """The same MP24 generator, field for field, with its KSPACING scaled."""

    # pymatgen is imported here, not at module level: the capability producer imports the registry, and so this
    # module, with the standard library only.
    from pymatgen.io.vasp.sets import MP24StaticSet

    from backend.calculations.validation_input_sets import ScaledKspacingMP24RelaxSet, ScaledKspacingMP24StaticSet

    cls = ScaledKspacingMP24StaticSet if isinstance(generator, MP24StaticSet) else ScaledKspacingMP24RelaxSet
    values = {field.name: getattr(generator, field.name) for field in fields(generator) if field.init}
    return cls(**values, kspacing_factor=kspacing_factor)
