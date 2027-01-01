"""
New-calculation admission policy.

The registry and the shared workflow validators describe what a BMD Compute
workflow *is*: they decide whether a WorkflowSpec is structurally valid and
are also used to read historical submission records, monitor states, results
and prepared runs. They therefore keep accepting every combination BMD Compute
has ever executed, including HSE06 stages with SOC.

This module decides something narrower: which structurally valid workflows
BMD Compute accepts as *new* calculations. It is applied once, at the
authoritative build boundary (``main.build_submission_state_from_structure``),
after automatic default treatments have been resolved, so it covers Desired
Output, Custom and legacy purpose/theory/modifier requests on the build,
prepare and submit routes alike. It is never applied when reading existing
records.

HSE06 + SOC is excluded from new calculations as a product-support
limitation: the combination can be exceptionally computationally expensive
and may need system-specific convergence and resource settings. This is not a
statement that HSE06 + SOC is scientifically invalid.

PBE is retired as a level of theory for new calculations (policy 2; PBEsol
amendment, r2SCAN spec section 13.3, signed by Lee Burton 1 Jan 2027): PBEsol
is the single semi-local base. Records of earlier PBE runs stay readable,
because the registry still accepts PBE structurally.
"""

from __future__ import annotations

from typing import Any

from backend.calculations.models import (
    RETIRED_THEORIES,
    Modifier,
    StageSpec,
    StageType,
    Theory,
    WorkflowSpec,
)
from backend.calculations.registry import (
    PHONON_SUPPORTED_SCOPE_TEXT,
    CalculationValidationError,
    modifier_display_name,
    theory_display_name,
    validate_workflow_spec,
)


ADMISSION_POLICY_ID = "bmd_compute.new_calculation_admission"
# Version 2 (r2SCAN spec section 13.3): retired theories (PBE) are refused,
# and phonon workflows are PBEsol throughout (phonon workflow 4).
ADMISSION_POLICY_VERSION = 2
HSE06_SOC_NOT_SUPPORTED_CODE = "hse06_soc_not_supported_for_new_calculations"
RETIRED_THEORY_CODE = "retired_theory_for_new_calculations"
RETIRED_THEORY_MESSAGE = (
    "PBE is no longer offered for new calculations: since 1 January 2027 PBEsol "
    "is BMD Compute's single semi-local level of theory, beside the r2SCAN "
    "standard and HSE06. Results of earlier PBE calculations remain readable."
)

# (theory, modifier) pairs that are structurally valid, and remain readable in
# historical records, but are not accepted for new calculations.
UNSUPPORTED_NEW_CALCULATION_COMBINATIONS: tuple[tuple[Theory, Modifier], ...] = (
    (Theory.HSE06, Modifier.SOC),
)

HSE06_SOC_NOT_SUPPORTED_MESSAGE = (
    "HSE06 + SOC is not currently supported for automatic execution. "
    "This combination can be exceptionally computationally expensive and may "
    "require system-specific convergence and resource settings. HSE06 and "
    "r2SCAN+SOC or PBEsol+SOC remain available separately."
)
# Phonon workflows are limited to non-magnetic, collinear, plain-PBEsol
# calculations on every stage (phonon workflow 4, r2SCAN spec section 13.1):
# the relax that produces the structure and the force calculations must use
# the same Hamiltonian, and magnetic, SOC, DFT+U and hybrid phonons are not
# supported. The diagnostic code keeps its v2.0.0 string, because records
# store it.
PHONONS_UNSUPPORTED_TREATMENT_CODE = "phonons_require_nonmagnetic_pbe"
PHONON_THEORY = Theory.PBESOL
PHONON_EXCLUDED_MODIFIERS = frozenset(
    {Modifier.SPIN_POLARIZED, Modifier.SOC, Modifier.DFT_U}
)

HSE06_SOC_OMITTED_TITLE = "HSE06 + SOC is not currently supported by BMD Compute."
HSE06_SOC_OMITTED_MESSAGE = (
    "Spin–orbit coupling has been omitted from the HSE06 stages of this "
    "workflow. For materials containing heavy elements, this may significantly "
    "affect the predicted electronic structure, including band ordering and "
    "band gaps."
)


def stage_is_admissible_for_new_calculation(stage: StageSpec) -> bool:
    """Return whether a stage's theory/modifier combination is open to new calculations.

    A retired theory (PBE since r2SCAN spec section 13) is closed with every
    modifier combination; its records stay readable.
    """

    if Theory.from_value(stage.theory) in RETIRED_THEORIES:
        return False
    return not _stage_has_unsupported_combination(stage)


def _stage_has_unsupported_combination(stage: StageSpec) -> bool:
    """Whether a stage carries an excluded theory/modifier pair (HSE06 + SOC)."""

    theory = Theory.from_value(stage.theory)
    modifiers = {Modifier.from_value(item) for item in stage.modifiers}
    return any(
        theory is blocked_theory and blocked_modifier in modifiers
        for blocked_theory, blocked_modifier in UNSUPPORTED_NEW_CALCULATION_COMBINATIONS
    )


def modifier_is_admissible_for_new_theory(
    theory: Theory | str,
    modifier: Modifier | str,
) -> bool:
    normalized_theory = Theory.from_value(theory)
    normalized_modifier = Modifier.from_value(modifier)
    return (normalized_theory, normalized_modifier) not in UNSUPPORTED_NEW_CALCULATION_COMBINATIONS


def inadmissible_stage_indices(workflow: WorkflowSpec) -> tuple[int, ...]:
    """1-based indices of stages with an excluded combination (HSE06 + SOC).

    Retired theories are refused separately, by ``require_current_theories``.
    """

    return tuple(
        index
        for index, stage in enumerate(workflow.stages, start=1)
        if _stage_has_unsupported_combination(stage)
    )


def require_admissible_new_calculation(workflow: WorkflowSpec) -> WorkflowSpec:
    """
    Reject a new calculation that contains an unsupported combination.

    The workflow is first validated structurally with the shared validator, so
    this check only ever narrows what that validator accepts.
    """

    normalized = validate_workflow_spec(workflow)
    require_current_theories(normalized)
    blocked = inadmissible_stage_indices(normalized)
    if not blocked:
        require_admissible_phonon_workflow(normalized)
        return normalized

    stage_text = _stage_list_text(blocked)
    raise CalculationValidationError(
        HSE06_SOC_NOT_SUPPORTED_MESSAGE,
        suggestion=(
            f"Remove SOC from HSE06 {stage_text}, or use an r2SCAN+SOC Static Energy "
            "for a spin–orbit-coupled calculation."
        ),
        diagnostic={
            "code": HSE06_SOC_NOT_SUPPORTED_CODE,
            "policy_id": ADMISSION_POLICY_ID,
            "policy_version": ADMISSION_POLICY_VERSION,
            "stage_indices": list(blocked),
        },
    )


def retired_theory_stage_indices(workflow: WorkflowSpec) -> tuple[int, ...]:
    """1-based indices of stages at a retired theory (PBE)."""

    return tuple(
        index
        for index, stage in enumerate(workflow.stages, start=1)
        if Theory.from_value(stage.theory) in RETIRED_THEORIES
    )


def require_current_theories(workflow: WorkflowSpec) -> WorkflowSpec:
    """Refuse a new calculation with a stage at a retired theory (r2SCAN spec section 13.3)."""

    blocked = retired_theory_stage_indices(workflow)
    if not blocked:
        return workflow
    raise CalculationValidationError(
        RETIRED_THEORY_MESSAGE,
        suggestion=(
            f"Choose PBEsol for {_stage_list_text(blocked)} (the semi-local level of "
            "theory), or r2SCAN (the BMD standard)."
        ),
        diagnostic={
            "code": RETIRED_THEORY_CODE,
            "policy_id": ADMISSION_POLICY_ID,
            "policy_version": ADMISSION_POLICY_VERSION,
            "stage_indices": list(blocked),
            "theories": sorted({workflow.stages[index - 1].theory.value for index in blocked}),
        },
    )


def phonon_workflow_problem_stages(workflow: WorkflowSpec) -> tuple[int, ...]:
    """1-based indices of stages that a phonon workflow may not contain."""

    if not any(stage.stage_type is StageType.PHONON_FORCES for stage in workflow.stages):
        return ()
    return tuple(
        index
        for index, stage in enumerate(workflow.stages, start=1)
        if stage.theory is not PHONON_THEORY
        or stage.modifiers.intersection(PHONON_EXCLUDED_MODIFIERS)
    )


def require_admissible_phonon_workflow(workflow: WorkflowSpec) -> WorkflowSpec:
    blocked = phonon_workflow_problem_stages(workflow)
    if not blocked:
        return workflow
    treatments = sorted(
        {
            modifier_display_name(modifier)
            for index in blocked
            for modifier in workflow.stages[index - 1].modifiers.intersection(
                PHONON_EXCLUDED_MODIFIERS
            )
        }
        | {
            theory_display_name(workflow.stages[index - 1].theory)
            for index in blocked
            if workflow.stages[index - 1].theory is not PHONON_THEORY
        }
    )
    raise CalculationValidationError(
        (
            "Phonon workflows are not available with "
            f"{', '.join(treatments)} ({_stage_list_text(blocked)})."
        ),
        suggestion=PHONON_SUPPORTED_SCOPE_TEXT,
        diagnostic={
            "code": PHONONS_UNSUPPORTED_TREATMENT_CODE,
            "policy_id": ADMISSION_POLICY_ID,
            "policy_version": ADMISSION_POLICY_VERSION,
            "stage_indices": list(blocked),
        },
    )


def unsupported_new_calculation_combinations_payload() -> list[dict[str, Any]]:
    """Browser-facing description of the combinations new calculations exclude."""

    return [
        {
            "theory": theory.value,
            "theory_label": theory_display_name(theory),
            "modifier": modifier.value,
            "modifier_label": modifier_display_name(modifier),
            "message": HSE06_SOC_NOT_SUPPORTED_MESSAGE,
        }
        for theory, modifier in UNSUPPORTED_NEW_CALCULATION_COMBINATIONS
    ]


def _stage_list_text(indices: tuple[int, ...]) -> str:
    numbers = [str(index) for index in indices]
    if len(numbers) == 1:
        return f"stage {numbers[0]}"
    return "stages " + ", ".join(numbers[:-1]) + f" and {numbers[-1]}"


__all__ = [
    "ADMISSION_POLICY_ID",
    "ADMISSION_POLICY_VERSION",
    "HSE06_SOC_NOT_SUPPORTED_CODE",
    "HSE06_SOC_NOT_SUPPORTED_MESSAGE",
    "HSE06_SOC_OMITTED_MESSAGE",
    "HSE06_SOC_OMITTED_TITLE",
    "PHONONS_UNSUPPORTED_TREATMENT_CODE",
    "PHONON_EXCLUDED_MODIFIERS",
    "PHONON_THEORY",
    "RETIRED_THEORY_CODE",
    "RETIRED_THEORY_MESSAGE",
    "require_current_theories",
    "retired_theory_stage_indices",
    "phonon_workflow_problem_stages",
    "require_admissible_phonon_workflow",
    "UNSUPPORTED_NEW_CALCULATION_COMBINATIONS",
    "inadmissible_stage_indices",
    "modifier_is_admissible_for_new_theory",
    "require_admissible_new_calculation",
    "stage_is_admissible_for_new_calculation",
    "unsupported_new_calculation_combinations_payload",
]
