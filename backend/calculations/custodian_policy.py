from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from importlib import metadata


BMD_CUSTODIAN_POLICY_ID = "bmd_compute.vasp"
# Version 2 (r2SCAN spec PR 4, section 4.5): the r2SCAN standard's jobs
# (PBEsol pre-relax, r2SCAN relax and static) run atomate2 0.1.5's default
# handlers, LargeSigmaHandler included; only FrozenJobErrorHandler stays
# excluded. The LargeSigmaHandler exclusions below stay with the relaxations
# and phonon forces of the declared exceptions, PBEsol since the PBEsol
# amendment (r2SCAN spec section 13.1; v2.0.0: PBE). Whether a stage is one of
# the standard's jobs is its job identity (``r2scan_standard.implicit_job``),
# not its theory: a PBEsol stage is the standard's pre-relax only when marked.
BMD_CUSTODIAN_POLICY_VERSION = 2
BMD_CUSTODIAN_POLICY_RATIONALE = (
    "Output-file inactivity alone is not sufficient evidence for BMD to "
    "terminate a VASP calculation."
)
FROZEN_JOB_HANDLER = "custodian.vasp.handlers.FrozenJobErrorHandler"
LARGE_SIGMA_HANDLER = "custodian.vasp.handlers.LargeSigmaHandler"
# Phonon displacement calculations keep one SIGMA for the whole force set:
# LargeSigmaHandler would lower SIGMA separately in each displacement of a
# metal, so force constants would mix forces from different smearing widths.
PHONON_FORCE_HANDLER_EXCLUSIONS = (LARGE_SIGMA_HANDLER,)
# Geometry Optimisation stages (BMD Standard Geometry Relaxation v1) also keep
# the planned SIGMA: the relaxed structure must be a minimum of the same
# smearing as the phonon displacement forces that may consume it, and a
# run-time SIGMA would make the relaxation methodology depend on Custodian.
RELAX_HANDLER_EXCLUSIONS = (LARGE_SIGMA_HANDLER,)
# r2SCAN stages are always jobs of the r2SCAN standard (policy 2): no
# exclusion beyond FrozenJobErrorHandler.
R2SCAN_STANDARD_THEORIES = frozenset({"r2scan"})
HSE_BAND_STRUCTURE_CUSTODIAN_ERROR_EXCLUSIONS = ("auto_nbands",)

# BMD Compute v1 unsuccessful-stage policy. atomate2 decides, from its task
# document, whether a VASP stage succeeded (electronically and, for
# relaxations, ionically converged). BMD owns what happens next: an
# unsuccessful stage raises, so the flow fails and no dependent stage runs.
# This is passed explicitly to every maker as ``stop_children_kwargs`` rather
# than inherited from atomate2's mutable ``VASP_HANDLE_UNSUCCESSFUL`` setting
# (environment variable or ~/.atomate2.yaml). It does not change any
# convergence criterion.
#
# Rationale (Lee Burton, 28 Dec 2026): a later stage starts from the previous
# stage's output, so after a stage VASP did not converge there is nothing it
# can correctly start from. That is VASP's verdict, not one of BMD's: Lee
# approved BMD Compute saying that VASP could not converge the stage and so
# gives no result for it, "but that's it". The stages that did finish and
# converge before it are still returned, marked with the job's state.
UNSUCCESSFUL_STAGE_HANDLING = "error"
UNSUCCESSFUL_STAGE_POLICY_SOURCE = (
    "backend.calculations.custodian_policy.unsuccessful_stage_stop_children_kwargs"
)


def unsuccessful_stage_stop_children_kwargs() -> dict:
    """``stop_children_kwargs`` for every BMD-constructed atomate2 VASP maker."""

    # bmd-criterion: RC-005
    return {"handle_unsuccessful": UNSUCCESSFUL_STAGE_HANDLING}


def bmd_custodian_handlers(*, excluded_vasp_errors=(), excluded_handlers=()) -> tuple:
    """Return independent atomate2 default handlers with BMD exclusions applied."""

    from atomate2.vasp.run import DEFAULT_HANDLERS
    from custodian.vasp.handlers import VaspErrorHandler

    excluded = set(excluded_vasp_errors or ())
    skipped = {FROZEN_JOB_HANDLER, *(excluded_handlers or ())}
    handlers = []
    for handler in DEFAULT_HANDLERS:
        if _qualified_name(handler) in skipped:
            continue
        if isinstance(handler, VaspErrorHandler) and excluded:
            handlers.append(
                _vasp_error_handler_without_errors(
                    handler,
                    VaspErrorHandler,
                    excluded,
                )
            )
        else:
            handlers.append(deepcopy(handler))

    return tuple(handlers)


def custodian_handlers_excluding_errors(excluded_errors) -> tuple:
    """Compatibility facade for callers that customize VaspErrorHandler."""

    return bmd_custodian_handlers(excluded_vasp_errors=excluded_errors)


def hse_band_structure_run_vasp_kwargs() -> dict:
    return {
        "handlers": bmd_custodian_handlers(
            excluded_vasp_errors=vasp_error_exclusions_for_stage(
                "band_structure",
                "hse06",
            )
        )
    }


def handler_exclusions_for_stage(stage_type, theory=None, *, standard_job: bool = False) -> tuple[str, ...]:
    """Whole Custodian handlers a stage does not run (beyond FrozenJobErrorHandler).

    ``standard_job`` is True for a job of the r2SCAN standard
    (``r2scan_standard.implicit_job``), which runs atomate2's defaults.
    """

    # bmd-criterion: none - selects which Custodian handlers run (run settings); Custodian, not BMD, judges the run
    if standard_job or (theory is not None and _enum_value(theory) in R2SCAN_STANDARD_THEORIES):
        return ()
    if _enum_value(stage_type) == "phonon_forces":
        return PHONON_FORCE_HANDLER_EXCLUSIONS
    if _enum_value(stage_type) == "relax":
        return RELAX_HANDLER_EXCLUSIONS
    return ()


def relax_run_vasp_kwargs(run_vasp_kwargs=None) -> dict:
    """``run_vasp_kwargs`` for Geometry Optimisation stages (no LargeSigmaHandler)."""

    kwargs = dict(run_vasp_kwargs or {})
    kwargs["handlers"] = bmd_custodian_handlers(excluded_handlers=RELAX_HANDLER_EXCLUSIONS)
    return kwargs


def phonon_force_run_vasp_kwargs(run_vasp_kwargs=None) -> dict:
    """``run_vasp_kwargs`` for phonon displacement calculations."""

    kwargs = dict(run_vasp_kwargs or {})
    kwargs["handlers"] = bmd_custodian_handlers(excluded_handlers=PHONON_FORCE_HANDLER_EXCLUSIONS)
    return kwargs


def vasp_error_exclusions_for_stage(stage_type, theory) -> tuple[str, ...]:
    """Return reviewed stage-local exclusions from VaspErrorHandler."""

    if _enum_value(theory) == "hse06" and _enum_value(stage_type) in {
        "dos",
        "band_structure",
    }:
        return HSE_BAND_STRUCTURE_CUSTODIAN_ERROR_EXCLUSIONS
    return ()


def resolved_custodian_policy(stage_type, theory, *, standard_job: bool = False) -> dict:
    """Describe the JSON-safe policy used for one executable VASP stage."""

    exclusions = vasp_error_exclusions_for_stage(stage_type, theory)
    handler_exclusions = handler_exclusions_for_stage(stage_type, theory, standard_job=standard_job)
    handlers = bmd_custodian_handlers(excluded_vasp_errors=exclusions, excluded_handlers=handler_exclusions)

    return {
        "policy_id": BMD_CUSTODIAN_POLICY_ID,
        "policy_version": BMD_CUSTODIAN_POLICY_VERSION,
        "stage": {
            "stage_type": _enum_value(stage_type),
            "theory": _enum_value(theory),
        },
        "handlers": [_policy_object_description(handler) for handler in handlers],
        "explicit_handler_exclusions": [FROZEN_JOB_HANDLER, *handler_exclusions],
        "vasp_error_exclusions": list(exclusions),
        "validators": {
            "source": "atomate2.vasp.run._DEFAULT_VALIDATORS",
            "explicit_override": None,
            "resolved": _default_validator_descriptions(),
        },
        "unsuccessful_stage": {
            "stop_children_kwargs": unsuccessful_stage_stop_children_kwargs(),
            "source": UNSUCCESSFUL_STAGE_POLICY_SOURCE,
        },
        "walltime_authority": "slurm",
        "walltime_handler": None,
        "custodian_version": _package_version("custodian"),
        "implementation_source": (
            "backend.calculations.custodian_policy.bmd_custodian_handlers"
        ),
        "rationale": BMD_CUSTODIAN_POLICY_RATIONALE,
    }


def _default_validator_descriptions() -> list[dict]:
    from atomate2.vasp.run import _DEFAULT_VALIDATORS

    return [_policy_object_description(validator) for validator in _DEFAULT_VALIDATORS]


def _policy_object_description(value) -> dict:
    serialized = value.as_dict() if hasattr(value, "as_dict") else {}
    module = serialized.pop("@module", type(value).__module__)
    class_name = serialized.pop("@class", type(value).__name__)
    serialized.pop("@version", None)
    return {
        "class": f"{module}.{class_name}",
        "configuration": _json_safe_value(serialized),
    }


def _qualified_name(value) -> str:
    return f"{type(value).__module__}.{type(value).__name__}"


def _enum_value(value) -> str:
    return str(getattr(value, "value", value or "")).strip().lower()


def _package_version(package_name: str) -> str:
    try:
        return str(metadata.version(package_name))
    except metadata.PackageNotFoundError:
        return "unavailable"


def _json_safe_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe_value(item) for item in value]
    return str(value)


def _vasp_error_handler_without_errors(handler, handler_cls, excluded_errors: set[str]):
    available_errors = list(getattr(handler_cls, "error_msgs", {}))
    current_subset = list(getattr(handler, "errors_subset_to_catch", available_errors))
    errors_subset = [
        error
        for error in current_subset
        if error not in excluded_errors
    ]
    output_filename = getattr(handler, "output_filename", "vasp.out")
    vtst_fixes = getattr(handler, "vtst_fixes", False)

    try:
        return handler_cls(
            output_filename=output_filename,
            errors_subset_to_catch=errors_subset,
            vtst_fixes=vtst_fixes,
        )
    except TypeError:
        return handler_cls(
            output_filename=output_filename,
            errors_subset_to_catch=errors_subset,
        )


__all__ = [
    "BMD_CUSTODIAN_POLICY_ID",
    "BMD_CUSTODIAN_POLICY_RATIONALE",
    "BMD_CUSTODIAN_POLICY_VERSION",
    "FROZEN_JOB_HANDLER",
    "LARGE_SIGMA_HANDLER",
    "PHONON_FORCE_HANDLER_EXCLUSIONS",
    "RELAX_HANDLER_EXCLUSIONS",
    "relax_run_vasp_kwargs",
    "HSE_BAND_STRUCTURE_CUSTODIAN_ERROR_EXCLUSIONS",
    "bmd_custodian_handlers",
    "custodian_handlers_excluding_errors",
    "handler_exclusions_for_stage",
    "phonon_force_run_vasp_kwargs",
    "hse_band_structure_run_vasp_kwargs",
    "resolved_custodian_policy",
    "vasp_error_exclusions_for_stage",
]
