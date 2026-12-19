from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from backend.calculations.dispersion import (
    DEFAULT_DISPERSION_METHOD,
    dispersion_option_payload,
)
from backend.calculations.dft_u_policy import (
    CONSIDERATION_ID as DFT_U_CONSIDERATION_ID,
    DECISION_APPLY as DFT_U_DECISION_APPLY,
    FROZEN_OPTION_KEY as DFT_U_OPTION_KEY,
    POLICY_ID as DFT_U_POLICY_ID,
    POLICY_VERSION as DFT_U_POLICY_VERSION,
    PARAMETER_SOURCE as DFT_U_PARAMETER_SOURCE,
)
from backend.calculations.admission import (
    ADMISSION_POLICY_ID,
    ADMISSION_POLICY_VERSION,
    HSE06_SOC_OMITTED_MESSAGE,
    HSE06_SOC_OMITTED_TITLE,
    modifier_is_admissible_for_new_theory,
)
from backend.calculations.models import Modifier, StageSpec, StageType, Theory, WorkflowSpec
from backend.calculations import phase_diagram_recipe
from backend.calculations.registry import (
    CalculationValidationError,
    modifier_display_name,
    stage_display_name,
    theory_display_name,
    validate_stage_spec,
    validate_workflow_spec,
)


"""
Automatic treatment resolution for BMD-managed Desired Output workflows.

This module turns an already parsed structure and a backend-owned Desired Output
base recipe into the executable WorkflowSpec BMD Compute will run. It reuses the
existing Method Consideration evidence layer; Custom workflow remains
user-managed and should not be passed through this resolver.
"""


SPIN_CONSIDERATION_ID = "spin.always_on"
# The policy v1-v7 element-screen spin consideration; kept for earlier records.
SPIN_COMPOSITION_SCREEN_CONSIDERATION_ID = "spin.composition_screen"
SPIN_PHONONS_NOT_APPLIED_CODE = "spin_not_applied_phonons_non_magnetic"
SPIN_PHONONS_NOT_APPLIED_REASON = (
    "Not applied: phonons are non-magnetic. BMD Compute runs phonon workflows "
    "(the relaxation and the force calculations) without spin polarisation, "
    "and refuses structures that contain an element of the spin screen."
)
DISPERSION_CONSIDERATION_ID = "dispersion.two_dimensional_connectivity"
DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID = "dispersion.zero_dimensional_connectivity"
# Either connectivity trigger (2D layered, 0D molecular) applies the same D3.
DISPERSION_CONSIDERATION_IDS = (
    DISPERSION_CONSIDERATION_ID,
    DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID,
)
SOC_CONSIDERATION_ID = "soc.heavy_elements"
AUTOMATIC_APPLICATION_APPLIED = "applied"
AUTOMATIC_APPLICATION_ADVISORY = "advisory"
AUTOMATIC_APPLICATION_NOT_APPLICABLE = "not_applicable"
# A treatment the policy triggered but BMD Compute omitted from some stages
# because the resulting combination is not supported for new calculations
# (backend.calculations.admission). Presented as a red warning, never silently.
AUTOMATIC_APPLICATION_OMITTED_UNSUPPORTED = "omitted_unsupported_combination"
SOC_OMITTED_UNSUPPORTED_CODE = "soc_omitted_from_hse06_stages"
SOC_EXCLUDED_STAGE_TYPES = frozenset({StageType.RELAX})
SOC_NOT_APPLICABLE_REASON = (
    "BMD Compute keeps geometry optimisation stages non-SOC, and this Desired "
    "Output contains no stage that receives SOC."
)
IMPLEMENTATION_SOURCE = "backend.calculations.default_treatments"
DIMENSIONALITY_ANALYSIS_FAILED = "analysis_failed"
DIMENSIONALITY_FAILURE_DIAGNOSTIC_CODE = (
    "automatic_dispersion_dimensionality_analysis_failed"
)
DFT_U_STAGE_TYPES = frozenset({StageType.RELAX, StageType.STATIC})
DFT_U_NO_STAGE_REASON = (
    "This Desired Output has no PBE Geometry Optimisation or Static Energy "
    "stage, so automatic DFT+U has nowhere to apply."
)


@dataclass(frozen=True)
class AppliedDefaultTreatment:
    consideration_id: str
    modifier: Modifier | str
    display_name: str
    stage_indices: tuple[int, ...]
    stage_applications: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "modifier", Modifier.from_value(self.modifier))
        object.__setattr__(
            self,
            "stage_indices",
            tuple(int(index) for index in self.stage_indices),
        )
        object.__setattr__(
            self,
            "stage_applications",
            tuple(_json_safe_mapping(application) for application in self.stage_applications),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "consideration_id": self.consideration_id,
            "modifier": self.modifier.value,
            "display_name": self.display_name,
            "application_state": AUTOMATIC_APPLICATION_APPLIED,
            "stage_indices": list(self.stage_indices),
            "stage_applications": [
                dict(application)
                for application in self.stage_applications
            ],
            "source": IMPLEMENTATION_SOURCE,
        }


@dataclass(frozen=True)
class ResolvedDefaultWorkflow:
    base_workflow: WorkflowSpec
    resolved_workflow: WorkflowSpec
    applied_treatments: tuple[AppliedDefaultTreatment, ...] = field(default_factory=tuple)
    advisory_consideration_ids: tuple[str, ...] = field(default_factory=tuple)
    desired_output: str | None = None
    mode: str = "bmd_managed_desired_output"
    not_applicable_considerations: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    dft_u: Mapping[str, Any] | None = None
    omitted_treatments: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    # Set only for a recipe with its own policy (the phase-diagram static);
    # ``to_dict`` omits the key otherwise, so ordinary plans are unchanged.
    recipe_policy: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_workflow", validate_workflow_spec(self.base_workflow))
        object.__setattr__(self, "resolved_workflow", validate_workflow_spec(self.resolved_workflow))
        object.__setattr__(
            self,
            "applied_treatments",
            tuple(self.applied_treatments),
        )
        object.__setattr__(
            self,
            "advisory_consideration_ids",
            tuple(str(item) for item in self.advisory_consideration_ids),
        )
        object.__setattr__(
            self,
            "not_applicable_considerations",
            tuple(_json_safe_mapping(item) for item in self.not_applicable_considerations),
        )
        if self.dft_u is not None:
            object.__setattr__(self, "dft_u", _json_safe_mapping(self.dft_u))
        object.__setattr__(
            self,
            "omitted_treatments",
            tuple(_json_safe_mapping(item) for item in self.omitted_treatments),
        )
        if self.recipe_policy is not None:
            object.__setattr__(self, "recipe_policy", _json_safe_mapping(self.recipe_policy))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "mode": self.mode,
            "desired_output": self.desired_output,
            "base_workflow": self.base_workflow.to_dict(),
            "resolved_workflow": self.resolved_workflow.to_dict(),
            "applied_treatments": [
                treatment.to_dict()
                for treatment in self.applied_treatments
            ],
            "advisory_consideration_ids": list(self.advisory_consideration_ids),
            "not_applicable_considerations": [
                dict(item)
                for item in self.not_applicable_considerations
            ],
            "dft_u": dict(self.dft_u) if self.dft_u is not None else None,
            "omitted_treatments": [
                dict(item)
                for item in self.omitted_treatments
            ],
            "source": IMPLEMENTATION_SOURCE,
        }
        if self.recipe_policy is not None:
            payload["recipe_policy"] = dict(self.recipe_policy)
        return payload


def resolve_default_treatments(
    structure,
    base_workflow: WorkflowSpec,
    *,
    desired_output: str | None = None,
) -> ResolvedDefaultWorkflow:
    """
    Resolve BMD automatic treatments for a Desired Output base workflow.

    The function is deterministic for the supplied parsed structure and base
    workflow. It does not mutate the structure or the supplied WorkflowSpec.
    """

    normalized_base = validate_workflow_spec(base_workflow)
    phase_diagram = phase_diagram_recipe.is_phase_diagram_recipe(normalized_base.recipe)
    payload = _method_consideration_payload(structure, workflow=normalized_base)
    return _resolve_from_payload(normalized_base, payload, desired_output=desired_output)


def resolve_composition_treatments(
    structure,
    base_workflow: WorkflowSpec,
    *,
    desired_output: str | None = None,
) -> ResolvedDefaultWorkflow:
    """
    Resolve only the composition-level automatic treatments (structure search).

    A structure search shares one INCAR set across every candidate, so it may
    carry only what depends on the composition alone: spin polarisation from
    the element screen (``spin.composition_screen``, applied to every stage
    when the composition contains a screen element), DFT+U and SOC, by the
    same rules and generators as :func:`resolve_default_treatments`. No
    structure-dependent rule is evaluated: no bonded-connectivity DFT-D3 (so
    the cell passed in, for example a placeholder of the formula unit, cannot
    trigger it) and no always-on spin, which a finalist receives from the
    ordinary calculation of its structure. Lab decision (Lee Burton, Dec 2026):
    searches keep the element-screen spin; finalists are always spin-polarised.
    """

    from backend.calculations.method_considerations import (
        composition_method_consideration_payload,
    )

    normalized_base = validate_workflow_spec(base_workflow)
    payload = composition_method_consideration_payload(structure, workflow=normalized_base)
    return _resolve_from_payload(normalized_base, payload, desired_output=desired_output)


def _resolve_from_payload(
    normalized_base: WorkflowSpec,
    payload: Mapping[str, Any],
    *,
    desired_output: str | None,
) -> ResolvedDefaultWorkflow:
    dimensionality = dict(
        ((payload.get("structure_observations") or {}).get("dimensionality") or {})
    )
    # Dimensionality only decides automatic dispersion, which the phase-diagram
    # static never uses, so a failed analysis does not block that recipe.
    if dimensionality.get("status") == DIMENSIONALITY_ANALYSIS_FAILED and not phase_diagram:
        raise CalculationValidationError(
            (
                "BMD Compute could not determine whether automatic van der Waals "
                "correction is required because structure dimensionality analysis failed."
            ),
            suggestion=(
                "Review the structure and try again, or use Custom workflow to choose "
                "van der Waals correction explicitly."
            ),
            diagnostic={
                "code": DIMENSIONALITY_FAILURE_DIAGNOSTIC_CODE,
                "policy": "fail_closed",
                "desired_output": desired_output,
                "observation": _json_safe_mapping(dimensionality),
            },
        )
    consideration_ids = tuple(
        str(consideration.get("id"))
        for consideration in payload.get("considerations", ())
    )
    spin_screen_elements = _spin_screen_elements(payload)
    _reject_phonons_requiring_excluded_treatments(
        normalized_base,
        consideration_ids,
        _dft_u_evaluation(payload),
        spin_screen_elements=spin_screen_elements,
        desired_output=desired_output,
    )

    stages = tuple(normalized_base.stages)
    applied: list[AppliedDefaultTreatment] = []
    not_applicable: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []

    if SPIN_CONSIDERATION_ID in consideration_ids:
        if _is_phonon_workflow(normalized_base):
            not_applicable.append(
                {
                    "consideration_id": SPIN_CONSIDERATION_ID,
                    "modifier": Modifier.SPIN_POLARIZED.value,
                    "code": SPIN_PHONONS_NOT_APPLIED_CODE,
                    "reason": SPIN_PHONONS_NOT_APPLIED_REASON,
                }
            )
        else:
            # Every stage, SOC stages included: an automatic SOC stage is then
            # Spin Polarised and starts from the pymatgen/Materials Project
            # moments as vector MAGMOM along SAXIS, whatever the element
            # screen says (lab decision, Dec 2026; docs/methodology.md
            # section 6). VASP lets the moments evolve from there.
            stages, treatment = _apply_spin_polarisation(stages)
            if treatment is not None:
                applied.append(treatment)
    elif SPIN_COMPOSITION_SCREEN_CONSIDERATION_ID in consideration_ids:
        # Composition-level resolution (structure search): the element screen
        # applies spin to every stage, as policy v1-v7 did.
        stages, treatment = _apply_spin_polarisation(
            stages,
            consideration_id=SPIN_COMPOSITION_SCREEN_CONSIDERATION_ID,
        )
        if treatment is not None:
            applied.append(treatment)

    dispersion_consideration_id = next(
        (
            consideration_id
            for consideration_id in DISPERSION_CONSIDERATION_IDS
            if consideration_id in consideration_ids
        ),
        None,
    )
    if dispersion_consideration_id is not None:
        stages, treatment = _apply_dispersion(
            stages,
            consideration_id=dispersion_consideration_id,
        )
        if treatment is not None:
            applied.append(treatment)

    if SOC_CONSIDERATION_ID in consideration_ids:
        stages, treatment, omission = _apply_soc(stages)
        if treatment is not None:
            applied.append(treatment)
        if omission is not None:
            omitted.append(omission)
        if treatment is None and omission is None:
            not_applicable.append(
                {
                    "consideration_id": SOC_CONSIDERATION_ID,
                    "modifier": Modifier.SOC.value,
                    "reason": SOC_NOT_APPLICABLE_REASON,
                }
            )

    dft_u_evaluation = _dft_u_evaluation(payload)
    if dft_u_evaluation is not None:
        if dft_u_evaluation.get("decision") == DFT_U_DECISION_APPLY:
            stages, treatment = _apply_dft_u(stages, dft_u_evaluation["parameters"])
            if treatment is not None:
                applied.append(treatment)
            else:
                not_applicable.append(
                    {
                        "consideration_id": DFT_U_CONSIDERATION_ID,
                        "modifier": Modifier.DFT_U.value,
                        "reason": DFT_U_NO_STAGE_REASON,
                    }
                )
        else:
            not_applicable.append(
                {
                    "consideration_id": DFT_U_CONSIDERATION_ID,
                    "modifier": Modifier.DFT_U.value,
                    "reason": str(dft_u_evaluation.get("gate_reason") or ""),
                    "gate": dft_u_evaluation.get("gate"),
                }
            )

    recipe_policy = None
    if phase_diagram:
        stages, applied, recipe_policy = phase_diagram_recipe.apply_phase_diagram_recipe(
            stages,
            applied,
            consideration_ids,
            make_treatment=_recipe_treatment,
        )
        # A dispersion trigger the recipe removed is not applicable here (and
        # never shown as an advisory to add it).
        for consideration_id in recipe_policy["dispersion"]["removed_triggers"]:
            not_applicable.append(
                {
                    "consideration_id": consideration_id,
                    "modifier": Modifier.DISPERSION.value,
                    "reason": phase_diagram_recipe.DISPERSION_NOT_APPLICABLE_REASON,
                }
            )

    resolved = validate_workflow_spec(
        WorkflowSpec(
            stages=stages,
            label=normalized_base.label,
            recipe=normalized_base.recipe,
        )
    )
    if phase_diagram:
        phase_diagram_recipe.require_no_dispersion(resolved.stages)
    applied_ids = {treatment.consideration_id for treatment in applied}
    not_applicable_ids = {item["consideration_id"] for item in not_applicable}
    omitted_ids = {item["consideration_id"] for item in omitted}
    advisory_ids = tuple(
        consideration_id
        for consideration_id in consideration_ids
        if consideration_id not in applied_ids
        and consideration_id not in not_applicable_ids
        and consideration_id not in omitted_ids
    )
    return ResolvedDefaultWorkflow(
        base_workflow=normalized_base,
        resolved_workflow=resolved,
        applied_treatments=tuple(applied),
        advisory_consideration_ids=advisory_ids,
        desired_output=desired_output,
        not_applicable_considerations=tuple(not_applicable),
        dft_u=dft_u_evaluation,
        omitted_treatments=tuple(omitted),
        recipe_policy=recipe_policy,
    )


def _recipe_treatment(
    consideration_id: str,
    modifier: Modifier,
    stages: Iterable[StageSpec],
) -> AppliedDefaultTreatment:
    """A treatment a recipe applies itself to every stage (phase-diagram spin)."""

    resolved = []
    for index, stage in enumerate(stages, start=1):
        _validate_automatic_stage(stage, modifier=modifier, consideration_id=consideration_id)
        resolved.append(_stage_application(index, stage))
    return AppliedDefaultTreatment(
        consideration_id=consideration_id,
        modifier=modifier,
        display_name=modifier_display_name(modifier),
        stage_indices=tuple(application["stage_index"] for application in resolved),
        stage_applications=tuple(resolved),
    )


def automatic_default_treatment_policy() -> dict[str, Any]:
    return {
        "scope": (
            "BMD Compute executable methodology for BMD-managed Desired Output "
            "workflows: the automatic treatments BMD Compute applies"
        ),
        "source": IMPLEMENTATION_SOURCE,
        "applies_to": {
            "workflow_mode": "bmd_managed_desired_output",
            "custom_workflow": "preserved_without_automatic_changes",
        },
        "failure_policy": {
            "dimensionality_analysis": {
                "status": DIMENSIONALITY_ANALYSIS_FAILED,
                "action": "reject_before_preview_preparation_or_submission",
                "diagnostic_code": DIMENSIONALITY_FAILURE_DIAGNOSTIC_CODE,
            }
        },
        "treatments": [
            {
                "consideration_id": SPIN_CONSIDERATION_ID,
                "modifier": Modifier.SPIN_POLARIZED.value,
                "display_name": modifier_display_name(Modifier.SPIN_POLARIZED),
                "trigger_source": "backend.calculations.method_considerations",
                "trigger": "always (every structure), as in the Materials Project",
                "application": "all stages in the selected BMD-managed Desired Output workflow",
                "incar_effect": {"ISPIN": 2},
                "initial_magnetic_moments": (
                    "pymatgen/Materials Project MPRelaxSet moments, ferromagnetic "
                    "start, 0.6 uB for elements without a listed value"
                ),
                "soc_stages": (
                    "automatic SOC stages are Spin Polarised too, so they start from "
                    "the pymatgen/Materials Project moments as vector MAGMOM along "
                    "SAXIS for every structure; non-magnetic heavy-element compounds "
                    "may keep small spurious moments and need extra SCF steps"
                ),
                "phonon_workflows": SPIN_PHONONS_NOT_APPLIED_REASON,
                "replaces": SPIN_COMPOSITION_SCREEN_CONSIDERATION_ID,
                "support_guard": "backend.calculations.registry.validate_stage_spec",
            },
            {
                "consideration_id": DISPERSION_CONSIDERATION_ID,
                "modifier": Modifier.DISPERSION.value,
                "display_name": modifier_display_name(Modifier.DISPERSION),
                "trigger_source": "backend.calculations.method_considerations",
                "method": DEFAULT_DISPERSION_METHOD,
                "incar_effect": {"IVDW": 12},
                "application": [
                    {"stage_type": StageType.RELAX.value, "theory": Theory.PBE.value},
                    {"stage_type": StageType.STATIC.value, "theory": Theory.PBE.value},
                    {"stage_type": StageType.PHONON_FORCES.value, "theory": Theory.PBE.value},
                ],
                "support_guard": "backend.calculations.registry.validate_stage_spec",
            },
            {
                "consideration_id": DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID,
                "modifier": Modifier.DISPERSION.value,
                "display_name": modifier_display_name(Modifier.DISPERSION),
                "trigger_source": "backend.calculations.method_considerations",
                "method": DEFAULT_DISPERSION_METHOD,
                "incar_effect": {"IVDW": 12},
                "application": [
                    {"stage_type": StageType.RELAX.value, "theory": Theory.PBE.value},
                    {"stage_type": StageType.STATIC.value, "theory": Theory.PBE.value},
                    {"stage_type": StageType.PHONON_FORCES.value, "theory": Theory.PBE.value},
                ],
                "support_guard": "backend.calculations.registry.validate_stage_spec",
            },
            {
                "consideration_id": SOC_CONSIDERATION_ID,
                "modifier": Modifier.SOC.value,
                "display_name": modifier_display_name(Modifier.SOC),
                "trigger_source": "backend.calculations.method_considerations",
                "application": (
                    "every non-relaxation PBE stage in the selected BMD-managed "
                    "Desired Output workflow"
                ),
                "excluded_stage_types": sorted(
                    stage_type.value for stage_type in SOC_EXCLUDED_STAGE_TYPES
                ),
                "omitted_theories": [Theory.HSE06.value],
                "omission": {
                    "application_state": AUTOMATIC_APPLICATION_OMITTED_UNSUPPORTED,
                    "reason": (
                        "HSE06 + SOC is not supported for new calculations "
                        "(product-support limitation); SOC is omitted from HSE06 "
                        "stages and the omission is recorded and shown as a red warning"
                    ),
                    "admission_policy_id": ADMISSION_POLICY_ID,
                    "admission_policy_version": ADMISSION_POLICY_VERSION,
                },
                "executable": "vasp_ncl",
                "initial_magnetic_moments": (
                    "pymatgen/Materials Project moments as vector MAGMOM along SAXIS: "
                    "automatic SOC stages are always Spin Polarised (method "
                    "considerations policy v8); a Custom SOC stage starts from zero "
                    "unless it is Spin Polarised or the structure contains an element "
                    "of the spin screen"
                ),
                "support_guard": "backend.calculations.registry.validate_stage_spec",
            },
            {
                "consideration_id": DFT_U_CONSIDERATION_ID,
                "modifier": Modifier.DFT_U.value,
                "display_name": modifier_display_name(Modifier.DFT_U),
                "policy_id": DFT_U_POLICY_ID,
                "policy_version": DFT_U_POLICY_VERSION,
                "trigger_source": "backend.calculations.dft_u_policy",
                "trigger": (
                    "pymatgen/Materials Project GGA+U rule: O or F is the most "
                    "electronegative element and an element with a non-zero MP U "
                    "value is present"
                ),
                "d0_gate": (
                    "suppress only when every charge-balanced pymatgen "
                    "oxidation-state guess places every triggering element at d0; "
                    "no guess keeps the Materials Project rule"
                ),
                "parameters": DFT_U_PARAMETER_SOURCE + ", unchanged",
                "application": [
                    {"stage_type": StageType.RELAX.value, "theory": Theory.PBE.value},
                    {"stage_type": StageType.STATIC.value, "theory": Theory.PBE.value},
                ],
                "excluded_theories": [Theory.HSE06.value],
                "frozen_parameters": "stage option 'dft_u', verified against the generated INCAR at run time",
                "support_guard": "backend.calculations.registry.validate_stage_spec",
            },
        ],
        "advisory_only": [],
        "phonon_workflows": {
            "excluded_treatments": [
                Modifier.SPIN_POLARIZED.value,
                Modifier.SOC.value,
                Modifier.DFT_U.value,
            ],
            "action": "reject_before_preview_preparation_or_submission",
            "diagnostic_code": PHONONS_EXCLUDED_TREATMENT_CODE,
            "dispersion": "applied to the relax and the phonon force stage alike",
            "spin": (
                "never applied (phonons are non-magnetic, ISPIN = 1); refused only "
                "when the structure contains an element of the spin screen"
            ),
        },
    }


def _apply_spin_polarisation(
    stages: Iterable[StageSpec],
    *,
    consideration_id: str = SPIN_CONSIDERATION_ID,
) -> tuple[tuple[StageSpec, ...], AppliedDefaultTreatment | None]:
    resolved_stages: list[StageSpec] = []
    stage_applications: list[dict[str, Any]] = []
    for index, stage in enumerate(stages, start=1):
        resolved = _stage_with_modifier(stage, Modifier.SPIN_POLARIZED)
        _validate_automatic_stage(
            resolved,
            modifier=Modifier.SPIN_POLARIZED,
            consideration_id=consideration_id,
        )
        resolved_stages.append(resolved)
        stage_applications.append(_stage_application(index, resolved))

    if not stage_applications:
        return tuple(resolved_stages), None
    return tuple(resolved_stages), AppliedDefaultTreatment(
        consideration_id=consideration_id,
        modifier=Modifier.SPIN_POLARIZED,
        display_name=modifier_display_name(Modifier.SPIN_POLARIZED),
        stage_indices=tuple(application["stage_index"] for application in stage_applications),
        stage_applications=tuple(stage_applications),
    )


def _apply_dispersion(
    stages: Iterable[StageSpec],
    *,
    consideration_id: str = DISPERSION_CONSIDERATION_ID,
) -> tuple[tuple[StageSpec, ...], AppliedDefaultTreatment | None]:
    resolved_stages: list[StageSpec] = []
    stage_applications: list[dict[str, Any]] = []
    for index, stage in enumerate(stages, start=1):
        if _stage_receives_default_dispersion(stage):
            resolved = _stage_with_default_dispersion(stage)
            _validate_automatic_stage(
                resolved,
                modifier=Modifier.DISPERSION,
                consideration_id=consideration_id,
            )
            stage_applications.append(_stage_application(index, resolved))
        else:
            resolved = stage
        resolved_stages.append(resolved)

    treatment = None
    if stage_applications:
        treatment = AppliedDefaultTreatment(
            consideration_id=consideration_id,
            modifier=Modifier.DISPERSION,
            display_name=modifier_display_name(Modifier.DISPERSION),
            stage_indices=tuple(
                application["stage_index"]
                for application in stage_applications
            ),
            stage_applications=tuple(stage_applications),
        )
    return tuple(resolved_stages), treatment


def _apply_soc(
    stages: Iterable[StageSpec],
) -> tuple[
    tuple[StageSpec, ...],
    AppliedDefaultTreatment | None,
    dict[str, Any] | None,
]:
    """
    Add SOC to every non-relaxation stage that may carry it in a new calculation.

    Stages whose theory may not be combined with SOC in new calculations
    (HSE06; see backend.calculations.admission) keep their existing modifiers
    and are returned in an explicit omission record, never dropped silently.
    """

    resolved_stages: list[StageSpec] = []
    stage_applications: list[dict[str, Any]] = []
    omitted_stages: list[dict[str, Any]] = []
    for index, stage in enumerate(stages, start=1):
        if stage.stage_type in SOC_EXCLUDED_STAGE_TYPES:
            resolved_stages.append(stage)
            continue
        if not _stage_receives_soc(stage):
            resolved_stages.append(stage)
            omitted_stages.append(_stage_application(index, stage))
            continue
        resolved = _stage_with_modifier(stage, Modifier.SOC)
        _validate_automatic_stage(
            resolved,
            modifier=Modifier.SOC,
            consideration_id=SOC_CONSIDERATION_ID,
        )
        resolved_stages.append(resolved)
        stage_applications.append(_stage_application(index, resolved))

    treatment = None
    if stage_applications:
        treatment = AppliedDefaultTreatment(
            consideration_id=SOC_CONSIDERATION_ID,
            modifier=Modifier.SOC,
            display_name=modifier_display_name(Modifier.SOC),
            stage_indices=tuple(
                application["stage_index"]
                for application in stage_applications
            ),
            stage_applications=tuple(stage_applications),
        )
    omission = None
    if omitted_stages:
        omission = {
            "consideration_id": SOC_CONSIDERATION_ID,
            "modifier": Modifier.SOC.value,
            "display_name": modifier_display_name(Modifier.SOC),
            "application_state": AUTOMATIC_APPLICATION_OMITTED_UNSUPPORTED,
            "code": SOC_OMITTED_UNSUPPORTED_CODE,
            "severity": "unsupported",
            "stage_indices": [stage["stage_index"] for stage in omitted_stages],
            "omitted_stages": omitted_stages,
            "title": HSE06_SOC_OMITTED_TITLE,
            "message": HSE06_SOC_OMITTED_MESSAGE,
            "admission_policy_id": ADMISSION_POLICY_ID,
            "admission_policy_version": ADMISSION_POLICY_VERSION,
            "source": IMPLEMENTATION_SOURCE,
        }
    return tuple(resolved_stages), treatment, omission


def _stage_receives_soc(stage: StageSpec) -> bool:
    """Whether automatic SOC reaches this stage (when SOC is triggered)."""

    return (
        stage.stage_type not in SOC_EXCLUDED_STAGE_TYPES
        and modifier_is_admissible_for_new_theory(stage.theory, Modifier.SOC)
    )


def _is_phonon_workflow(workflow: WorkflowSpec) -> bool:
    return any(stage.stage_type is StageType.PHONON_FORCES for stage in workflow.stages)


def _spin_screen_elements(payload: Mapping[str, Any]) -> tuple[str, ...]:
    """Elements of the spin screen (SPIN_TRIGGER_CLASSES) in the structure."""

    for consideration in payload.get("considerations", ()):
        if consideration.get("id") == SPIN_CONSIDERATION_ID:
            evidence = consideration.get("observed_evidence") or {}
            return tuple(str(element) for element in evidence.get("spin_screen_elements") or ())
        if consideration.get("id") == SPIN_COMPOSITION_SCREEN_CONSIDERATION_ID:
            return tuple(str(element) for element in consideration.get("trigger_elements") or ())
    return ()


def _dft_u_evaluation(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    for consideration in payload.get("considerations", ()):
        if consideration.get("id") == DFT_U_CONSIDERATION_ID:
            evidence = consideration.get("observed_evidence") or {}
            evaluation = evidence.get("dft_u_evaluation")
            return dict(evaluation) if isinstance(evaluation, Mapping) else None
    return None


def _stage_receives_default_dft_u(stage: StageSpec) -> bool:
    return stage.theory is Theory.PBE and stage.stage_type in DFT_U_STAGE_TYPES


def _apply_dft_u(
    stages: Iterable[StageSpec],
    parameters: Mapping[str, Any],
) -> tuple[tuple[StageSpec, ...], AppliedDefaultTreatment | None]:
    resolved_stages: list[StageSpec] = []
    stage_applications: list[dict[str, Any]] = []
    for index, stage in enumerate(stages, start=1):
        if not _stage_receives_default_dft_u(stage):
            resolved_stages.append(stage)
            continue
        options = dict(stage.options or {})
        options[DFT_U_OPTION_KEY] = _json_safe_mapping(parameters)
        resolved = StageSpec(
            stage_type=stage.stage_type,
            theory=stage.theory,
            modifiers=frozenset({*stage.modifiers, Modifier.DFT_U}),
            label=stage.label,
            options=options,
        )
        _validate_automatic_stage(
            resolved,
            modifier=Modifier.DFT_U,
            consideration_id=DFT_U_CONSIDERATION_ID,
        )
        resolved_stages.append(resolved)
        stage_applications.append(_stage_application(index, resolved))

    treatment = None
    if stage_applications:
        treatment = AppliedDefaultTreatment(
            consideration_id=DFT_U_CONSIDERATION_ID,
            modifier=Modifier.DFT_U,
            display_name=modifier_display_name(Modifier.DFT_U),
            stage_indices=tuple(
                application["stage_index"]
                for application in stage_applications
            ),
            stage_applications=tuple(stage_applications),
        )
    return tuple(resolved_stages), treatment


def _stage_receives_default_dispersion(stage: StageSpec) -> bool:
    # Phonon force stages receive the same correction as the relax that
    # produced their structure.
    return (
        stage.theory is Theory.PBE
        and stage.stage_type in {StageType.RELAX, StageType.STATIC, StageType.PHONON_FORCES}
    )


PHONONS_EXCLUDED_TREATMENT_CODE = "phonons_structure_requires_unsupported_treatment"


def _reject_phonons_requiring_excluded_treatments(
    workflow: WorkflowSpec,
    consideration_ids: tuple[str, ...],
    dft_u_evaluation: Mapping[str, Any] | None,
    *,
    spin_screen_elements: tuple[str, ...] = (),
    desired_output: str | None,
) -> None:
    """Fail closed when BMD would add a treatment phonons do not support.

    Spin polarisation, SOC and DFT+U are automatic BMD treatments. Applying
    them to a phonon workflow is not supported (Milestone A), and silently
    leaving them out would run a materially different Hamiltonian from the
    one BMD Compute chooses for the same structure in every other workflow.
    Spin is always on from policy v8, but phonons stay non-magnetic: a
    structure is refused only when it contains an element of the spin screen,
    where the magnetic and non-magnetic results may differ materially.
    """

    if not _is_phonon_workflow(workflow):
        return
    triggered: list[str] = []
    if spin_screen_elements:
        triggered.append(modifier_display_name(Modifier.SPIN_POLARIZED))
    if SOC_CONSIDERATION_ID in consideration_ids:
        triggered.append(modifier_display_name(Modifier.SOC))
    if dft_u_evaluation is not None and dft_u_evaluation.get("decision") == DFT_U_DECISION_APPLY:
        triggered.append(modifier_display_name(Modifier.DFT_U))
    if not triggered:
        return
    raise CalculationValidationError(
        (
            "Phonons are not available for this structure: BMD Compute would apply "
            f"{', '.join(triggered)}, which phonon workflows do not support yet."
        ),
        suggestion=(
            "Phonon calculations are currently available for non-magnetic materials "
            "with plain PBE (optionally with van der Waals correction)."
        ),
        diagnostic={
            "code": PHONONS_EXCLUDED_TREATMENT_CODE,
            "policy": "fail_closed",
            "desired_output": desired_output,
            "triggered_treatments": triggered,
        },
    )


def _stage_with_modifier(stage: StageSpec, modifier: Modifier) -> StageSpec:
    return StageSpec(
        stage_type=stage.stage_type,
        theory=stage.theory,
        modifiers=frozenset({*stage.modifiers, modifier}),
        label=stage.label,
        options=stage.options,
    )


def _stage_with_default_dispersion(stage: StageSpec) -> StageSpec:
    options = dict(stage.options or {})
    options.update(dispersion_option_payload(DEFAULT_DISPERSION_METHOD))
    return StageSpec(
        stage_type=stage.stage_type,
        theory=stage.theory,
        modifiers=frozenset({*stage.modifiers, Modifier.DISPERSION}),
        label=stage.label,
        options=options,
    )


def _validate_automatic_stage(
    stage: StageSpec,
    *,
    modifier: Modifier,
    consideration_id: str,
) -> None:
    try:
        validate_stage_spec(stage)
    except CalculationValidationError as exc:
        raise CalculationValidationError(
            (
                f"BMD automatic {modifier_display_name(modifier)} treatment could "
                f"not be applied to {stage_display_name(stage)} "
                f"({theory_display_name(stage.theory)})."
            ),
            suggestion=(
                "Choose Custom workflow to configure this treatment manually, "
                "or remove the triggering structure feature."
            ),
        ) from exc


def _stage_application(index: int, stage: StageSpec) -> dict[str, Any]:
    return {
        "stage_index": index,
        "stage_type": stage.stage_type.value,
        "stage_type_label": stage_display_name(stage),
        "theory": stage.theory.value,
        "theory_label": theory_display_name(stage.theory),
    }


def _method_consideration_payload(structure, *, workflow: WorkflowSpec) -> dict[str, Any]:
    from backend.calculations.method_considerations import method_consideration_payload

    return method_consideration_payload(structure, workflow=workflow)


def _json_safe_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(key): _json_safe_value(value)
        for key, value in sorted(dict(mapping or {}).items(), key=lambda item: str(item[0]))
    }


def _json_safe_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return _json_safe_mapping(value)
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    raise TypeError(f"Value is not JSON-native: {type(value).__name__}")


__all__ = [
    "AUTOMATIC_APPLICATION_ADVISORY",
    "AUTOMATIC_APPLICATION_APPLIED",
    "AUTOMATIC_APPLICATION_NOT_APPLICABLE",
    "AUTOMATIC_APPLICATION_OMITTED_UNSUPPORTED",
    "SOC_OMITTED_UNSUPPORTED_CODE",
    "AppliedDefaultTreatment",
    "DFT_U_CONSIDERATION_ID",
    "DFT_U_NO_STAGE_REASON",
    "DFT_U_STAGE_TYPES",
    "DIMENSIONALITY_FAILURE_DIAGNOSTIC_CODE",
    "DISPERSION_CONSIDERATION_ID",
    "DISPERSION_CONSIDERATION_IDS",
    "DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID",
    "ResolvedDefaultWorkflow",
    "SOC_CONSIDERATION_ID",
    "SOC_EXCLUDED_STAGE_TYPES",
    "SOC_NOT_APPLICABLE_REASON",
    "SPIN_COMPOSITION_SCREEN_CONSIDERATION_ID",
    "SPIN_CONSIDERATION_ID",
    "SPIN_PHONONS_NOT_APPLIED_CODE",
    "SPIN_PHONONS_NOT_APPLIED_REASON",
    "automatic_default_treatment_policy",
    "resolve_composition_treatments",
    "resolve_default_treatments",
]
