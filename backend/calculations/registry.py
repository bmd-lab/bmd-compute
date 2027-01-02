from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations

from backend.calculations.models import (
    RETIRED_THEORIES,
    CalculationSpec,
    Modifier,
    Purpose,
    StageSpec,
    StageType,
    Theory,
    WorkflowSpec,
)
from backend.calculations.dispersion import (
    DISPERSION_OPTION_KEY,
    dispersion_method_from_options,
)
from backend.calculations.dft_u_policy import FROZEN_OPTION_KEY as DFT_U_OPTION_KEY
from backend.calculations import geometry_relaxation
from backend.calculations import r2scan_standard
from backend.calculations import validation_plans
from backend.calculations.geometry_relaxation import (
    POTCAR_RECORD_OPTION_KEY,
    PROTOCOL_OPTION_KEY as GEOMETRY_RELAXATION_OPTION_KEY,
    V111_CUTOFF_OPTION_KEY,
    protocol_relaxation_stages,
)
from backend.calculations.geometry_convergence import OPTION_KEY as GEOMETRY_CONVERGENCE_OPTION_KEY
from backend.calculations.vasp_stage_definitions import (
    stage_inherits_previous_band_count,
    stage_reads_previous_charge_density,
)
from backend.calculations.stage_materialization import stage_type_is_executable
from backend.calculations.theory_policy import (
    CalculationStage,
    theory_default_potcar_functional,
    theory_supported_purposes,
    theory_supported_stages,
)


class CalculationValidationError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        suggestion: str | None = None,
        diagnostic: Mapping[str, object] | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.suggestion = suggestion
        self.diagnostic = dict(diagnostic) if diagnostic is not None else None


NON_EXECUTABLE_STAGE_CODE = "stage_type_not_executable"


_ACTIVE_UI_MODIFIERS = (
    Modifier.SPIN_POLARIZED,
    Modifier.DFT_U,
    Modifier.DISPERSION,
    Modifier.GAMMA_ONLY,
)

_PBE_RELAX_STATIC_MODIFIERS = _ACTIVE_UI_MODIFIERS

_PBE_ANALYSIS_WORKFLOW_MODIFIERS = (
    Modifier.SPIN_POLARIZED,
    Modifier.DFT_U,
    Modifier.GAMMA_ONLY,
)

_PBE_STATIC_MODIFIERS = (
    Modifier.SPIN_POLARIZED,
    Modifier.SOC,
    Modifier.DFT_U,
    Modifier.DISPERSION,
    Modifier.GAMMA_ONLY,
)

# PBEsol, the semi-local base (r2SCAN spec section 13). No DFT+U and no
# dispersion correction (decision A4, Lee Burton 1 Jan 2027: "+U and D3 are
# empirical corrections"); the PBE tuples above describe records of earlier
# runs, which stay readable.
_PBESOL_RELAX_STATIC_MODIFIERS = (
    Modifier.SPIN_POLARIZED,
    Modifier.GAMMA_ONLY,
)

_PBESOL_ANALYSIS_WORKFLOW_MODIFIERS = (
    Modifier.SPIN_POLARIZED,
    Modifier.GAMMA_ONLY,
)

_PBESOL_STATIC_MODIFIERS = (
    Modifier.SPIN_POLARIZED,
    Modifier.SOC,
    Modifier.GAMMA_ONLY,
)

_HSE06_SINGLE_STAGE_MODIFIERS = (
    Modifier.SPIN_POLARIZED,
    Modifier.GAMMA_ONLY,
)

_HSE06_STATIC_MODIFIERS = (
    Modifier.SPIN_POLARIZED,
    Modifier.SOC,
    Modifier.GAMMA_ONLY,
)

_HSE06_DOS_MODIFIERS = _HSE06_STATIC_MODIFIERS

_HSE06_BAND_STRUCTURE_MODIFIERS = (
    Modifier.SPIN_POLARIZED,
    Modifier.SOC,
)


def _modifier_subsets(
    modifiers: tuple[Modifier, ...],
) -> tuple[frozenset[Modifier], ...]:
    return tuple(
        frozenset(subset)
        for size in range(len(modifiers) + 1)
        for subset in combinations(modifiers, size)
    )


def _build_supported_compatibility_workflows() -> dict[
    tuple[Purpose, Theory, frozenset[Modifier]],
    str,
]:
    supported: dict[tuple[Purpose, Theory, frozenset[Modifier]], str] = {}

    for modifiers in _modifier_subsets(_PBE_STATIC_MODIFIERS):
        supported[(Purpose.STATIC, Theory.PBE, modifiers)] = "static"

    for modifiers in _modifier_subsets(_PBE_RELAX_STATIC_MODIFIERS):
        supported[(Purpose.RELAX, Theory.PBE, modifiers)] = "relax"
        supported[(Purpose.RELAX_STATIC, Theory.PBE, modifiers)] = "relax_static"
        supported[(Purpose.DOUBLE_RELAX, Theory.PBE, modifiers)] = "double_relax"
        supported[
            (
                Purpose.RELAX,
                Theory.PBE,
                frozenset({*modifiers, Modifier.IONS_ONLY}),
            )
        ] = "relax_ions"

    for modifiers in _modifier_subsets(_PBE_ANALYSIS_WORKFLOW_MODIFIERS):
        supported[(Purpose.DOS, Theory.PBE, modifiers)] = "dos"
        if Modifier.GAMMA_ONLY not in modifiers:
            supported[(Purpose.BAND_STRUCTURE, Theory.PBE, modifiers)] = "band_structure"

    for modifiers in _modifier_subsets(_PBESOL_STATIC_MODIFIERS):
        supported[(Purpose.STATIC, Theory.PBESOL, modifiers)] = "static"

    for modifiers in _modifier_subsets(_PBESOL_RELAX_STATIC_MODIFIERS):
        supported[(Purpose.RELAX, Theory.PBESOL, modifiers)] = "relax"
        supported[(Purpose.RELAX_STATIC, Theory.PBESOL, modifiers)] = "relax_static"
        supported[(Purpose.DOUBLE_RELAX, Theory.PBESOL, modifiers)] = "double_relax"
        supported[
            (
                Purpose.RELAX,
                Theory.PBESOL,
                frozenset({*modifiers, Modifier.IONS_ONLY}),
            )
        ] = "relax_ions"

    for modifiers in _modifier_subsets(_PBESOL_ANALYSIS_WORKFLOW_MODIFIERS):
        supported[(Purpose.DOS, Theory.PBESOL, modifiers)] = "dos"
        if Modifier.GAMMA_ONLY not in modifiers:
            supported[(Purpose.BAND_STRUCTURE, Theory.PBESOL, modifiers)] = "band_structure"

    for modifiers in _modifier_subsets(_HSE06_SINGLE_STAGE_MODIFIERS):
        supported[(Purpose.RELAX, Theory.HSE06, modifiers)] = "relax"
        supported[(Purpose.RELAX_STATIC, Theory.HSE06, modifiers)] = "relax_static"

    for modifiers in _modifier_subsets(_HSE06_STATIC_MODIFIERS):
        supported[(Purpose.STATIC, Theory.HSE06, modifiers)] = "static"

    return supported


_SUPPORTED_COMPATIBILITY_WORKFLOWS = _build_supported_compatibility_workflows()

# Legacy workflow names in records of earlier runs: always PBE.
_LEGACY_WORKFLOW_SPECS = {
    "static": CalculationSpec(Purpose.STATIC, Theory.PBE),
    "relax": CalculationSpec(Purpose.RELAX, Theory.PBE),
    "relax_static": CalculationSpec(Purpose.RELAX_STATIC, Theory.PBE),
    "double_relax": CalculationSpec(Purpose.DOUBLE_RELAX, Theory.PBE),
    "dos": CalculationSpec(Purpose.DOS, Theory.PBE),
    "band_structure": CalculationSpec(Purpose.BAND_STRUCTURE, Theory.PBE),
    "relax_ions": CalculationSpec(Purpose.RELAX, Theory.PBE, {Modifier.IONS_ONLY}),
}

_LEGACY_POTCAR_THEORIES = {
    "PBE": Theory.PBE,
    "PBE_52": Theory.PBE,
    "PBE_54": Theory.PBE,
    "PBE_64": Theory.PBE,
}

_PURPOSE_DISPLAY_NAMES = {
    Purpose.RELAX: "Geometry Optimisation",
    Purpose.RELAX_STATIC: "Geometry Optimisation + Static Energy",
    Purpose.DOUBLE_RELAX: "Double Geometry Optimisation",
    Purpose.STATIC: "Static Energy",
    Purpose.DOS: "Density of States",
    Purpose.BAND_STRUCTURE: "Band Structure",
    Purpose.DIELECTRIC: "Dielectric Properties",
}

_STAGE_DISPLAY_NAMES = {
    StageType.RELAX: "Geometry Optimisation",
    StageType.STATIC: "Static Energy",
    StageType.DOS: "Density of States",
    StageType.BAND_STRUCTURE: "Band Structure",
    StageType.PHONON_FORCES: "Phonon Force Calculations",
}

_STAGE_DESCRIPTIONS = {
    StageType.RELAX: "Optimise the atomic structure.",
    StageType.STATIC: "Calculate a converged single-point total energy.",
    StageType.DOS: "Calculate the electronic density of states after a static calculation.",
    StageType.BAND_STRUCTURE: "Calculate the electronic band structure after a static calculation.",
    StageType.PHONON_FORCES: (
        "Calculate finite-displacement forces on Phonopy-generated supercells of the "
        "relaxed structure, then derive force constants and phonon frequencies with Phonopy."
    ),
}

_STAGE_PURPOSES = {
    StageType.RELAX: Purpose.RELAX,
    StageType.STATIC: Purpose.STATIC,
    StageType.DOS: Purpose.DOS,
    StageType.BAND_STRUCTURE: Purpose.BAND_STRUCTURE,
}

_PURPOSE_STAGE_TYPES = {
    Purpose.RELAX: (StageType.RELAX,),
    Purpose.STATIC: (StageType.STATIC,),
    Purpose.RELAX_STATIC: (StageType.RELAX, StageType.STATIC),
    Purpose.DOUBLE_RELAX: (StageType.RELAX, StageType.RELAX),
    Purpose.DOS: (StageType.RELAX, StageType.STATIC, StageType.DOS),
    Purpose.BAND_STRUCTURE: (
        StageType.RELAX,
        StageType.STATIC,
        StageType.BAND_STRUCTURE,
    ),
}

# Phonon scope: non-magnetic, collinear, plain PBEsol for the whole workflow
# (phonon workflow 4, r2SCAN spec section 13.1), with no dispersion
# correction. Phonon records of earlier runs are PBE, optionally with
# DFT-D3/D3(BJ) on the relax and the forces; they stay readable.
_PBE_PHONON_FORCE_MODIFIERS = (Modifier.DISPERSION,)
_PBESOL_PHONON_FORCE_MODIFIERS = ()
PHONON_UNSUPPORTED_MODIFIER_CODE = "phonon_forces_unsupported_modifier"
PHONON_SUPPORTED_SCOPE_TEXT = (
    "Phonon calculations are available for non-magnetic materials with plain "
    "PBEsol: spin polarisation, SOC, DFT+U, van der Waals correction and HSE06 "
    "are not supported for phonons."
)

_DISPERSION_STAGE_TYPES = frozenset(
    {StageType.RELAX, StageType.STATIC, StageType.PHONON_FORCES}
)

_TERMINAL_ANALYSIS_STAGES = {
    StageType.DOS,
    StageType.BAND_STRUCTURE,
}

_PURPOSE_DESCRIPTIONS = {
    Purpose.RELAX: "Optimise the atomic structure before analysis or follow-up calculations.",
    Purpose.RELAX_STATIC: "Optimise the structure and then calculate a final static energy.",
    Purpose.DOUBLE_RELAX: "Run two consecutive geometry optimisations, using the first final structure as the second starting structure.",
    Purpose.STATIC: "Calculate a single-point total energy for the supplied structure.",
    Purpose.DOS: "Calculate the electronic density of states.",
    Purpose.BAND_STRUCTURE: "Calculate the electronic band structure.",
    Purpose.DIELECTRIC: "Calculate dielectric response properties.",
}

_PURPOSE_STAGE_DIRECTORIES = {
    Purpose.RELAX_STATIC: ("stage_01", "stage_02"),
    Purpose.DOUBLE_RELAX: ("relax_01", "relax_02"),
    Purpose.DOS: ("stage_01", "stage_02", "stage_03"),
    Purpose.BAND_STRUCTURE: ("stage_01", "stage_02", "stage_03"),
}

_THEORY_DISPLAY_NAMES = {
    Theory.PBE: "PBE",
    Theory.R2SCAN: "r2SCAN",
    Theory.PBESOL: "PBEsol",
    Theory.HSE06: "HSE06",
}

_MODIFIER_DISPLAY_NAMES = {
    Modifier.SPIN_POLARIZED: "Spin Polarised",
    Modifier.SOC: "Spin-Orbit Coupling (SOC)",
    Modifier.DFT_U: "DFT+U",
    Modifier.DISPERSION: "van der Waals correction",
    Modifier.GAMMA_ONLY: "Gamma-only",
    Modifier.IONS_ONLY: "Ions only",
}

_UNIMPLEMENTED_TOOLTIP = "Coming soon"
_MODIFIER_TOOLTIPS = {
    Modifier.SOC: (
        "SOC is available for PBEsol and r2SCAN Static Energy stages and runs with vasp_ncl. "
        "HSE06 + SOC is not currently supported for new calculations."
    ),
    # No DFT+U or van der Waals tooltip: neither option is offered since
    # v3.0.0 (NEW_CALCULATION_EXCLUDED_MODIFIERS; v2.0.0: "DFT+U is applied
    # only when explicitly selected." and "van der Waals correction for PBE
    # Geometry Optimisation and Static Energy stages.").
}

_UI_HIDDEN_MODIFIERS = {
    Modifier.GAMMA_ONLY,
    Modifier.IONS_ONLY,
}

# Never offered for a new calculation (r2SCAN spec sections 4.1, 4.2 and 13,
# decision A4): a Custom stage card shows no DFT+U or van der Waals checkbox
# (until v3.0.0 they were offered for PBE stages, and shown on every card).
# Records of earlier runs keep them; validation refuses them on new stages.
NEW_CALCULATION_EXCLUDED_MODIFIERS = frozenset({Modifier.DFT_U, Modifier.DISPERSION})

_UI_MODIFIER_ORDER = (
    Modifier.SPIN_POLARIZED,
    Modifier.SOC,
    Modifier.DFT_U,
    Modifier.DISPERSION,
    Modifier.GAMMA_ONLY,
)


def _recommended_workflow_recipes() -> tuple[dict, ...]:
    # PBEsol amendment (r2SCAN spec section 13.2): the "dos" and
    # "band_structure" recipes are PBEsol chains (v2.0.0: PBE).
    # Decision A2 (Lee Burton, 27 Dec 2026): the PBE "Geometry Optimisation",
    # "Static Energy", "Geometry Optimisation + Static Energy" and "Double
    # Geometry Optimisation" presets were removed with the r2SCAN switch. Under
    # D1 a Custom PBE relaxation or static must precede a PBE DOS, band
    # structure or phonon calculation, so each of them would be refused at
    # Build; their r2SCAN equivalents are the Desired Outputs. v1.11.0 offers
    # them. Records that name them stay readable (legacy Purpose identifiers).
    recipes = (
        (
            "geometry_relaxation",
            "BMD Standard Geometry Relaxation",
            "The BMD standard relaxation: a PBEsol pre-relaxation, then an r2SCAN relaxation.",
            WorkflowSpec(r2scan_standard.relaxation_stages(), recipe="geometry_relaxation"),
        ),
        (
            "dos",
            "Density of States",
            "Optimise, run a static calculation, then calculate the density of states (PBEsol).",
            WorkflowSpec(
                [
                    StageSpec(StageType.RELAX, Theory.PBESOL),
                    StageSpec(StageType.STATIC, Theory.PBESOL),
                    StageSpec(StageType.DOS, Theory.PBESOL),
                ],
                recipe="dos",
            ),
        ),
        (
            "band_structure",
            "Band Structure",
            "Optimise, run a static calculation, then calculate the band structure (PBEsol).",
            WorkflowSpec(
                [
                    StageSpec(StageType.RELAX, Theory.PBESOL),
                    StageSpec(StageType.STATIC, Theory.PBESOL),
                    StageSpec(StageType.BAND_STRUCTURE, Theory.PBESOL),
                ],
                recipe="band_structure",
            ),
        ),
    )
    return tuple(
        {
            "value": value,
            "label": label,
            "description": description,
            "workflow_spec": validate_workflow_spec(workflow_spec).to_dict(),
        }
        for value, label, description, workflow_spec in recipes
    )


# Desired Outputs that remain valid identifiers (machine API, BMD Run, historical
# records) but are no longer offered in the browser's Desired Output menu.
# ``energy_only`` keeps its original single-point meaning; students choose
# ``relaxed_energy`` instead, and fixed-geometry static energies remain
# available through Custom workflow. ``phase_diagram_static`` is the
# phase-diagram feature's own recipe (``backend.calculations.phase_diagram_recipe``),
# planned only by that feature.
BROWSER_HIDDEN_DESIRED_OUTPUTS = frozenset({"energy_only", "phase_diagram_static"})


def _desired_output_workflows() -> tuple[tuple[str, str, str, WorkflowSpec | None], ...]:
    return (
        (
            "relaxed_energy",
            "Relaxed Energy",
            "Optimises the crystal structure and calculates its final total energy.",
            # The r2SCAN standard, all three jobs (r2SCAN spec section 2.3).
            WorkflowSpec(r2scan_standard.standard_stages(), recipe="relaxed_energy"),
        ),
        (
            "energy_only",
            "Energy only",
            "Calculate an r2SCAN static total energy.",
            WorkflowSpec(
                [r2scan_standard.standard_stage(r2scan_standard.STATIC)],
                recipe="energy_only",
            ),
        ),
        (
            # Until BMD standard 3 this had ``energy_only``'s stage shape and was
            # listed after it so that shape alone still meant ``energy_only``.
            # ``energy_only`` is now the r2SCAN static; the phase-diagram static
            # is identified by its recorded recipe, never by shape.
            "phase_diagram_static",
            "Phase-diagram static",
            (
                "One spin-polarised r2SCAN static (the BMD standard static) with no "
                "dispersion correction, on an already relaxed geometry (Phase diagram)."
            ),
            # Recipe policy 2: the r2SCAN standard's static job (v1.11.0: a PBE static).
            WorkflowSpec(
                [r2scan_standard.standard_stage(r2scan_standard.STATIC)],
                recipe="phase_diagram_static",
            ),
        ),
        (
            "relaxed_structure",
            "Relaxed structure",
            "Relax the structure with the BMD standard: a PBEsol pre-relaxation, then an r2SCAN relaxation.",
            WorkflowSpec(
                r2scan_standard.relaxation_stages(),
                recipe="relaxed_structure",
            ),
        ),
        (
            "electronic_dos",
            "Electronic density of states",
            "Use BMD Compute's default staged workflow for an HSE06 density of states.",
            WorkflowSpec(
                [
                    # The r2SCAN standard's geometry (r2SCAN spec section 3,
                    # "HSE06 unchanged, on the r2SCAN geometry"); v1.11.0 used
                    # the PBE BMD Standard Geometry Relaxation.
                    *r2scan_standard.relaxation_stages(),
                    StageSpec(StageType.STATIC, Theory.HSE06),
                    StageSpec(StageType.DOS, Theory.HSE06),
                ],
                recipe="electronic_dos",
            ),
        ),
        (
            "electronic_band_structure",
            "Electronic band structure",
            "Use BMD Compute's default staged workflow for an HSE06 band structure.",
            WorkflowSpec(
                [
                    *r2scan_standard.relaxation_stages(),
                    StageSpec(StageType.STATIC, Theory.HSE06),
                    StageSpec(StageType.BAND_STRUCTURE, Theory.HSE06),
                ],
                recipe="electronic_band_structure",
            ),
        ),
        (
            "phonons",
            "Phonons",
            (
                "Relax the structure with the BMD Standard Geometry Relaxation protocol (two PBEsol "
                "passes), then run PBEsol "
                "finite-displacement force calculations and Phonopy analysis "
                "(non-magnetic materials only)."
            ),
            # Phonon workflow 4 (r2SCAN spec section 13.1): PBEsol throughout;
            # v2.0.0 ran PBE.
            WorkflowSpec(
                [
                    *protocol_relaxation_stages(Theory.PBESOL),
                    StageSpec(StageType.PHONON_FORCES, Theory.PBESOL),
                ],
                recipe="phonons",
            ),
        ),
        (
            "custom",
            "Custom workflow",
            "Configure stages and theories explicitly.",
            None,
        ),
    )


def _desired_output_options() -> tuple[dict, ...]:
    """The browser's Desired Output menu (hidden legacy identifiers excluded)."""

    options = []
    for value, label, description, workflow_spec in _desired_output_workflows():
        if value in BROWSER_HIDDEN_DESIRED_OUTPUTS:
            continue
        options.append(
            {
                "value": value,
                "label": label,
                "description": description,
                "workflow_spec": (
                    validate_workflow_spec(workflow_spec).to_dict()
                    if workflow_spec is not None
                    else None
                ),
            }
        )
    return tuple(options)


def desired_output_label(value: str | None) -> str | None:
    """The display label of a Desired Output identifier, hidden ones included."""

    output = (value or "").strip()
    for candidate, label, _, _ in _desired_output_workflows():
        if candidate == output:
            return label
    return None


def desired_output_workflow_spec(value: str | None) -> WorkflowSpec | None:
    output = (value or "").strip()
    for candidate, _, _, workflow_spec in _desired_output_workflows():
        if candidate == output and workflow_spec is not None:
            return validate_workflow_spec(workflow_spec)
    return None


def desired_output_from_workflow_spec(workflow: WorkflowSpec) -> str:
    normalized = validate_workflow_spec(workflow)
    shape = tuple((stage.stage_type, stage.theory) for stage in normalized.stages)
    for value, _, _, workflow_spec in _desired_output_workflows():
        if workflow_spec is None:
            continue
        candidate = validate_workflow_spec(workflow_spec)
        candidate_shape = tuple(
            (stage.stage_type, stage.theory)
            for stage in candidate.stages
        )
        if shape == candidate_shape:
            return value
    return "custom"


def validate_calculation_spec(spec: CalculationSpec) -> CalculationSpec:
    normalized = CalculationSpec(
        purpose=spec.purpose,
        theory=spec.theory,
        modifiers=spec.modifiers,
        label=spec.label,
    )
    key = _compatibility_key(normalized)

    if key not in _SUPPORTED_COMPATIBILITY_WORKFLOWS:
        raise _unsupported_combination_error(normalized, key)

    return normalized


def validate_stage_spec(stage: StageSpec) -> StageSpec:
    normalized = StageSpec(
        stage_type=stage.stage_type,
        theory=stage.theory,
        modifiers=stage.modifiers,
        label=stage.label,
        options=stage.options,
    )
    _validate_stage_support(normalized)

    return normalized


def validate_workflow_spec(workflow: WorkflowSpec) -> WorkflowSpec:
    normalized = WorkflowSpec(
        stages=[
            validate_stage_spec(stage)
            for stage in WorkflowSpec(
                stages=workflow.stages,
                label=workflow.label,
                recipe=workflow.recipe,
            ).stages
        ],
        label=workflow.label,
        recipe=workflow.recipe,
    )

    if not normalized.stages:
        raise CalculationValidationError(
            "Add at least one calculation stage.",
            suggestion="Choose a recommended workflow, or add a stage in Custom Workflow.",
        )

    _validate_dispersion_workflow_consistency(normalized)
    _validate_previous_stage_soc_consistency(normalized)

    _validate_phonon_force_stage_placement(normalized)
    geometry_relaxation.validate_workflow(normalized)

    for index, stage in enumerate(normalized.stages):
        stage_number = index + 1
        # bmd-criterion: none - workflow-definition rule (which stages exist and in what order); judges no result
        if stage.stage_type in _TERMINAL_ANALYSIS_STAGES and index != len(normalized.stages) - 1:
            raise CalculationValidationError(
                f"{stage_display_name(stage)} must be the final workflow stage.",
                suggestion="Move this stage to the end of the workflow.",
            )

        # bmd-criterion: none - workflow-definition rule (which stages exist and in what order); judges no result
        if stage.stage_type not in _TERMINAL_ANALYSIS_STAGES:
            continue

        if index == 0 or normalized.stages[index - 1].stage_type is not StageType.STATIC:
            raise CalculationValidationError(
                f"{stage_display_name(stage)} must follow a converged Static Energy stage.",
                suggestion=(
                    f"Add Static Energy immediately before stage {stage_number}, "
                    "or choose the recommended workflow."
                ),
            )

        previous_stage = normalized.stages[index - 1]
        if not _analysis_stage_accepts_precursor(stage, previous_stage):
            raise CalculationValidationError(
                f"{stage_display_name(stage)} must use the same level of theory as the preceding Static Energy stage.",
                suggestion=(
                    "Use matching levels of theory for the static and analysis stages, "
                    "or choose a validated recommended workflow."
                ),
            )

    return normalized


def _validate_phonon_force_stage_placement(workflow: WorkflowSpec) -> None:
    # A phonon force stage runs atomate2's phonon flow on the relaxed structure
    # of the stage before it, so it must directly follow a full (cell and ions)
    # Geometry Optimisation at its own theory, and nothing can consume its output.
    for index, stage in enumerate(workflow.stages):
        if stage.stage_type is not StageType.PHONON_FORCES:
            continue
        stage_number = index + 1
        if index != len(workflow.stages) - 1:
            raise CalculationValidationError(
                f"{stage_display_name(stage)} must be the final workflow stage.",
                suggestion="Move this stage to the end of the workflow.",
            )
        previous = workflow.stages[index - 1] if index > 0 else None
        if (
            previous is None
            or previous.stage_type is not StageType.RELAX
            or previous.theory is not stage.theory
            or Modifier.IONS_ONLY in previous.modifiers
        ):
            raise CalculationValidationError(
                (
                    f"{stage_display_name(stage)} must directly follow a full "
                    f"{theory_display_name(stage.theory)} Geometry Optimisation stage."
                ),
                suggestion=(
                    f"Add a {theory_display_name(stage.theory)} Geometry Optimisation "
                    f"immediately before stage {stage_number}, or choose the Phonons "
                    "Desired Output."
                ),
            )


def _validate_previous_stage_soc_consistency(workflow: WorkflowSpec) -> None:
    # Two consumers of previous-stage electronic data must agree with their
    # producer on SOC:
    # - a stage that restarts from the previous fixed charge density
    #   (ICHARG=11) reads that CHGCAR as-is, and a collinear and a
    #   non-collinear (SOC) CHGCAR are different objects;
    # - a stage whose atomate2 generator sizes NBANDS from the previous
    #   vasprun.xml (NonSCF and HSE06 DOS/Band Structure) would get roughly
    #   half the bands a non-collinear run needs, or twice what a collinear run
    #   needs, when SOC differs.
    # Stages that only inherit the structure are unaffected.
    for index, (previous_stage, current_stage) in enumerate(
        zip(workflow.stages, workflow.stages[1:]),
        start=2,
    ):
        reads_charge_density = stage_reads_previous_charge_density(
            current_stage.stage_type,
            current_stage.theory,
        )
        inherits_band_count = stage_inherits_previous_band_count(
            current_stage.stage_type,
            current_stage.theory,
        )
        if not reads_charge_density and not inherits_band_count:
            continue
        if reads_charge_density and (
            (Modifier.DFT_U in previous_stage.modifiers)
            != (Modifier.DFT_U in current_stage.modifiers)
        ):
            producer_u = "uses" if Modifier.DFT_U in previous_stage.modifiers else "does not use"
            consumer_u = "uses" if Modifier.DFT_U in current_stage.modifiers else "does not use"
            raise CalculationValidationError(
                (
                    f"{stage_display_name(current_stage)} (stage {index}) restarts from "
                    f"the fixed charge density of stage {index - 1}, which {producer_u} "
                    f"DFT+U, but stage {index} {consumer_u} DFT+U."
                ),
                suggestion=(
                    "Use the same DFT+U setting on both stages, or add a Static Energy "
                    "stage with the matching DFT+U setting immediately before this stage."
                ),
            )
        previous_soc = Modifier.SOC in previous_stage.modifiers
        current_soc = Modifier.SOC in current_stage.modifiers
        if previous_soc == current_soc:
            continue
        producer = "uses" if previous_soc else "does not use"
        consumer = "uses" if current_soc else "does not use"
        dependency = (
            f"restarts from the fixed charge density of stage {index - 1}"
            if reads_charge_density
            else f"takes its band count (NBANDS) from stage {index - 1}"
        )
        raise CalculationValidationError(
            (
                f"{stage_display_name(current_stage)} (stage {index}) {dependency}, "
                f"which {producer} Spin-Orbit Coupling (SOC), but stage {index} "
                f"{consumer} SOC."
            ),
            suggestion=(
                "Use the same SOC setting on both stages, or add a Static Energy "
                "stage with the matching SOC setting immediately before this stage."
            ),
        )


def _analysis_stage_accepts_precursor(
    stage: StageSpec,
    previous_stage: StageSpec,
) -> bool:
    if previous_stage.theory is stage.theory:
        return True

    if (
        stage.stage_type is StageType.DOS
        and stage.theory is Theory.HSE06
        # PBE: records of earlier runs; PBEsol since r2SCAN spec section 13.2.
        and previous_stage.theory in {Theory.PBE, Theory.PBESOL, Theory.HSE06}
    ):
        return True

    return False


def calculation_spec_from_legacy(
    workflow: str | None,
    potcar_functional: str | None = None,
) -> CalculationSpec:
    workflow_name = (workflow or "static").strip().lower()
    try:
        spec = _LEGACY_WORKFLOW_SPECS[workflow_name]
    except KeyError as exc:
        raise CalculationValidationError(f"Unsupported legacy workflow: {workflow!r}") from exc

    theory = _theory_from_legacy_potcar(potcar_functional)
    return validate_calculation_spec(
        CalculationSpec(
            purpose=spec.purpose,
            theory=theory,
            modifiers=spec.modifiers,
            label=spec.label,
        )
    )


def calculation_spec_from_flow_spec(flow_spec: dict | None) -> CalculationSpec:
    values = dict(flow_spec or {})
    if values.get("workflow_spec") or values.get("stages"):
        calculation_spec = calculation_spec_from_workflow_spec(
            workflow_spec_from_flow_spec(values)
        )
        if calculation_spec is None:
            raise CalculationValidationError(
                "This stage workflow cannot be represented as a legacy calculation.",
                suggestion="Use the stage workflow specification for this calculation.",
            )
        return calculation_spec

    if values.get("calculation_spec"):
        return validate_calculation_spec(
            CalculationSpec.from_dict(values.get("calculation_spec"))
        )

    return calculation_spec_from_legacy(
        values.get("workflow"),
        values.get("potcar_functional"),
    )


def workflow_spec_from_calculation_spec(spec: CalculationSpec) -> WorkflowSpec:
    normalized = validate_calculation_spec(spec)
    try:
        stage_types = _PURPOSE_STAGE_TYPES[normalized.purpose]
    except KeyError as exc:
        raise CalculationValidationError(
            f"{calculation_display_name(normalized)} is not available as a stage workflow yet.",
            suggestion="Choose one of the supported scientific workflows.",
        ) from exc

    return validate_workflow_spec(
        WorkflowSpec(
            [
                StageSpec(
                    stage_type=stage_type,
                    theory=normalized.theory,
                    modifiers=normalized.modifiers,
                )
                for stage_type in stage_types
            ],
            label=normalized.label,
            recipe=legacy_workflow_from_spec(normalized),
        )
    )


def workflow_spec_from_legacy(
    workflow: str | None,
    potcar_functional: str | None = None,
) -> WorkflowSpec:
    return workflow_spec_from_calculation_spec(
        calculation_spec_from_legacy(workflow, potcar_functional)
    )


def workflow_spec_from_flow_spec(flow_spec: dict | None) -> WorkflowSpec:
    values = dict(flow_spec or {})
    if values.get("workflow_spec"):
        return validate_workflow_spec(
            WorkflowSpec.from_dict(values.get("workflow_spec"))
        )

    if values.get("stages"):
        return validate_workflow_spec(
            WorkflowSpec(
                stages=values.get("stages"),
                label=values.get("label"),
                recipe=values.get("workflow"),
            )
        )

    return workflow_spec_from_calculation_spec(
        calculation_spec_from_flow_spec(values)
    )


def calculation_spec_from_workflow_spec(workflow: WorkflowSpec) -> CalculationSpec | None:
    normalized = validate_workflow_spec(workflow)
    stages = normalized.stages
    stage_types = tuple(stage.stage_type for stage in stages)
    # A frozen POTCAR record (or a stored v1.11.0 cutoff record) is derived
    # data (resolved again from the structure for every plan), not a
    # methodology choice, so it does not stop a stage sequence from matching
    # its legacy calculation; any other option (dispersion, frozen DFT+U, the
    # relaxation protocol) does. Builds always use the recorded workflow,
    # never a workflow rebuilt from this.
    if any(
        key not in POTCAR_RECORD_OPTION_KEYS
        for stage in stages
        for key in dict(stage.options or {})
    ):
        return None
    # A job of the r2SCAN standard (an r2SCAN stage, marked or not, or the
    # marked PBEsol pre-relax) builds atomate2's own MP24 maker and has no
    # legacy calculation. Unmarked PBEsol stages (r2SCAN spec section 13) have
    # the legacy calculations PBE stages had.
    if any(r2scan_standard.implicit_job(stage) is not None for stage in stages):
        return None

    def same_stage_policy() -> tuple[Theory, frozenset[Modifier]] | None:
        if not stages:
            return None
        theory = stages[0].theory
        modifiers = stages[0].modifiers
        if all(stage.theory is theory and stage.modifiers == modifiers for stage in stages):
            return theory, modifiers
        return None

    shared_policy = same_stage_policy()
    if stage_types == (StageType.RELAX,):
        stage = stages[0]
        return validate_calculation_spec(
            CalculationSpec(Purpose.RELAX, stage.theory, stage.modifiers, normalized.label)
        )

    if stage_types == (StageType.STATIC,):
        stage = stages[0]
        return validate_calculation_spec(
            CalculationSpec(Purpose.STATIC, stage.theory, stage.modifiers, normalized.label)
        )

    if stage_types == (StageType.RELAX, StageType.STATIC) and shared_policy:
        theory, modifiers = shared_policy
        return validate_calculation_spec(
            CalculationSpec(Purpose.RELAX_STATIC, theory, modifiers, normalized.label)
        )

    if stage_types == (StageType.RELAX, StageType.RELAX) and shared_policy:
        theory, modifiers = shared_policy
        try:
            return validate_calculation_spec(
                CalculationSpec(Purpose.DOUBLE_RELAX, theory, modifiers, normalized.label)
            )
        except CalculationValidationError:
            return None

    if stage_types == (StageType.RELAX, StageType.STATIC, StageType.DOS) and shared_policy:
        theory, modifiers = shared_policy
        try:
            return validate_calculation_spec(
                CalculationSpec(Purpose.DOS, theory, modifiers, normalized.label)
            )
        except CalculationValidationError:
            return None

    if (
        stage_types
        == (StageType.RELAX, StageType.STATIC, StageType.BAND_STRUCTURE)
        and shared_policy
    ):
        theory, modifiers = shared_policy
        try:
            return validate_calculation_spec(
                CalculationSpec(
                    Purpose.BAND_STRUCTURE,
                    theory,
                    modifiers,
                    normalized.label,
                )
            )
        except CalculationValidationError:
            return None

    return None


def legacy_workflow_from_spec(spec: CalculationSpec) -> str:
    normalized = validate_calculation_spec(spec)
    return _SUPPORTED_COMPATIBILITY_WORKFLOWS[_compatibility_key(normalized)]


def legacy_potcar_functional_from_spec(spec: CalculationSpec) -> str:
    normalized = validate_calculation_spec(spec)
    try:
        return theory_default_potcar_functional(normalized.theory)
    except ValueError as exc:
        raise CalculationValidationError(
            f"No legacy POTCAR functional for theory: {normalized.theory.value}"
        ) from exc


def calculation_stage_directories(spec: CalculationSpec) -> tuple[str, ...]:
    return workflow_stage_directories(workflow_spec_from_calculation_spec(spec))


def calculation_result_stage_directory(spec: CalculationSpec) -> str | None:
    stage_directories = calculation_stage_directories(spec)
    if not stage_directories:
        return None

    return stage_directories[-1]


def workflow_stage_directories(workflow: WorkflowSpec) -> tuple[str, ...]:
    normalized = validate_workflow_spec(workflow)
    if len(normalized.stages) <= 1:
        return ()

    if (
        len(normalized.stages) == 2
        and all(stage.stage_type is StageType.RELAX for stage in normalized.stages)
        and all(stage.theory is Theory.PBE for stage in normalized.stages)
    ):
        return ("relax_01", "relax_02")

    return tuple(
        f"stage_{index:02d}"
        for index in range(1, len(normalized.stages) + 1)
    )


# Stage options carry only BMD-supported treatment settings, never raw VASP
# input. ``dispersion`` is the user-selectable van der Waals method;
# ``dft_u`` holds the frozen +U parameters that automatic Desired Output
# resolution writes. Anything else - including ``incar`` and ``kpoints`` - is
# rejected, so a workflow spec cannot inject INCAR or KPOINTS values.
# ``geometry_relaxation`` marks the passes of the BMD Standard Geometry
# Relaxation and ``potcar_identity`` holds the POTCAR identity record frozen
# at planning (``backend.calculations.geometry_relaxation``).
# ``plane_wave_cutoff`` and ``geometry_convergence`` are accepted only so that
# stored v1.11.0-and-earlier workflows, which carry them, still validate when
# their results are read (``workflow_spec_from_flow_spec``); BMD Compute no
# longer plans, builds or accepts them from a client
# (``backend.calculations.geometry_relaxation``,
# ``backend.calculations.geometry_convergence``).
SUPPORTED_STAGE_OPTION_KEYS = frozenset(
    {
        DISPERSION_OPTION_KEY,
        DFT_U_OPTION_KEY,
        GEOMETRY_RELAXATION_OPTION_KEY,
        POTCAR_RECORD_OPTION_KEY,
        V111_CUTOFF_OPTION_KEY,
        GEOMETRY_CONVERGENCE_OPTION_KEY,
        r2scan_standard.OPTION_KEY,
        # r2SCAN spec PR 8: BMD-generated for Machine API validation plans only.
        validation_plans.OPTION_KEY,
    }
)
# The POTCAR record keys: BMD Compute's own records, never client input.
POTCAR_RECORD_OPTION_KEYS = frozenset({POTCAR_RECORD_OPTION_KEY, V111_CUTOFF_OPTION_KEY})
# Keys a client may supply in a Custom workflow. Frozen +U parameters and the
# POTCAR record are only produced by BMD Compute itself.
USER_STAGE_OPTION_KEYS = frozenset({DISPERSION_OPTION_KEY, GEOMETRY_RELAXATION_OPTION_KEY})


def _validate_stage_option_keys(stage: StageSpec, allowed=SUPPORTED_STAGE_OPTION_KEYS) -> None:
    unsupported = sorted(str(key) for key in dict(stage.options or {}) if key not in allowed)
    if not unsupported:
        return
    names = ", ".join(repr(key) for key in unsupported)
    raise CalculationValidationError(
        f"{stage_display_name(stage)} has unsupported stage option(s) {names}. "
        "BMD Compute does not accept INCAR, KPOINTS or other free-form settings "
        "in a workflow; stages may only use the supported Advanced Options.",
        suggestion="Remove the unsupported options and choose supported Advanced Options instead.",
    )


def validate_user_workflow_spec(workflow: WorkflowSpec) -> WorkflowSpec:
    """Validate a workflow supplied by a client (a Custom workflow).

    In addition to :func:`validate_workflow_spec`, stage options are limited to
    those a user may choose; BMD-generated options such as frozen +U parameters
    cannot be supplied from outside.
    """

    for stage in WorkflowSpec(stages=workflow.stages, label=workflow.label, recipe=workflow.recipe).stages:
        _validate_stage_option_keys(stage, USER_STAGE_OPTION_KEYS)
    validated = validate_workflow_spec(workflow)
    geometry_relaxation.require_current_protocol_version(validated)
    _validate_custom_pbe_precursors(validated)
    return validated


# Decision D1 (Lee Burton, 27 Dec 2026; r2SCAN spec section 3), carried to
# PBEsol by the PBEsol amendment (section 13.2, 1 Jan 2027): a Custom
# workflow may contain PBEsol Geometry Optimisation or Static Energy stages
# only as the precursor of a PBEsol analysis that the r2SCAN standard does not
# offer: a PBEsol density of states or band structure, or the PBEsol phonon
# forces of the declared phonon exception. A PBEsol relaxation or static whose
# result would be a semi-local energy or structure is refused. The diagnostic
# code keeps its v2.0.0 string, because records store it.
CUSTOM_PBE_PRECURSOR_CODE = "custom_pbe_stage_without_pbe_analysis"
_BASE_ANALYSIS_STAGE_TYPES = frozenset({StageType.DOS, StageType.BAND_STRUCTURE, StageType.PHONON_FORCES})


def _validate_custom_pbe_precursors(workflow: WorkflowSpec) -> None:
    stages = list(workflow.stages)
    for index, stage in enumerate(stages):
        if stage.theory is not Theory.PBESOL or stage.stage_type not in {StageType.RELAX, StageType.STATIC}:
            continue
        # The standard's pre-relax (a PBEsol relaxation directly followed by an
        # r2SCAN relaxation) is the r2SCAN standard's job, not an exception stage.
        if r2scan_standard.stage_job(stage) is not None or r2scan_standard.is_pre_relax_position(stages, index):
            continue
        # bmd-criterion: none - workflow-definition rule (which stages exist and in what order); judges no result
        if any(
            later.theory is Theory.PBESOL and later.stage_type in _BASE_ANALYSIS_STAGE_TYPES
            for later in stages[index + 1 :]
        ):
            continue
        raise CalculationValidationError(
            (
                f"Stage {index + 1} is a PBEsol {stage_display_name(stage)} that no PBEsol density "
                "of states, band structure or phonon calculation follows. BMD Compute's standard is "
                "r2SCAN; PBEsol relaxations and statics are offered only as the precursor of those "
                "PBEsol analyses."
            ),
            suggestion=(
                "Choose r2SCAN for this stage, or the BMD Standard Geometry Relaxation (the "
                "standard's PBEsol pre-relaxation and r2SCAN relaxation), or end the workflow with "
                "a PBEsol density of states, band structure or phonon calculation."
            ),
            diagnostic={"code": CUSTOM_PBE_PRECURSOR_CODE, "stage": index + 1, "decision": "D1"},
        )


def canonical_custom_workflow_spec(workflow: WorkflowSpec) -> WorkflowSpec:
    """A client-supplied (Custom) workflow in its canonical form.

    Validates it as :func:`validate_user_workflow_spec` does, then drops the
    descriptive metadata a client cannot own: the workflow ``recipe`` and
    ``label`` and each stage's ``label``. Those name BMD Compute's managed
    Desired Outputs and their display; a Custom workflow has none, exactly as
    the browser (which posts ``null``) and the machine API (which has no such
    fields) already send it. A frozen POTCAR record is dropped too:
    it is BMD-generated and resolved again for every request. Stage types, theories, modifiers and the
    user-selectable stage options are kept unchanged. Normalising instead of
    rejecting keeps stale browser pages working while ensuring a client cannot
    record a managed identity, or display name, on a Custom workflow.
    """

    # A POTCAR record is never user input: BMD Compute resolves it again for
    # every request. A record echoed back by a browser form (the
    # Custom workflow is carried between Build, Prepare and Submit) is dropped
    # rather than rejected; any other BMD-generated option is still refused.
    # The r2SCAN standard's marker is dropped the same way and derived again
    # from the stage sequence below (r2SCAN spec section 13.5).
    workflow = WorkflowSpec(
        stages=[
            StageSpec(
                stage.stage_type,
                stage.theory,
                stage.modifiers,
                label=stage.label,
                options={
                    key: value
                    for key, value in dict(stage.options or {}).items()
                    if key not in POTCAR_RECORD_OPTION_KEYS and key != r2scan_standard.OPTION_KEY
                },
            )
            for stage in WorkflowSpec(stages=workflow.stages, label=workflow.label, recipe=workflow.recipe).stages
        ],
        label=workflow.label,
        recipe=workflow.recipe,
    )
    validated = validate_user_workflow_spec(workflow)
    return validate_workflow_spec(
        WorkflowSpec(
            stages=r2scan_standard.mark_custom_pre_relaxations(
                StageSpec(
                    stage.stage_type,
                    stage.theory,
                    stage.modifiers,
                    label=None,
                    options=stage.options,
                )
                for stage in validated.stages
            ),
            label=None,
            recipe=None,
        )
    )


def _validate_stage_support(stage: StageSpec) -> None:
    # Representation-only stage types (for example the future phonon force
    # stage) fail closed here, before any other check: every Build, Prepare,
    # Submit and input-preview path validates its stages through this function.
    if not stage_type_is_executable(stage.stage_type):
        raise CalculationValidationError(
            f"{stage_display_name(stage)} stages are not available in BMD Compute yet.",
            suggestion="Choose a supported workflow.",
            diagnostic={
                "code": NON_EXECUTABLE_STAGE_CODE,
                "policy": "fail_closed",
                "stage_type": stage.stage_type.value,
            },
        )
    _validate_stage_option_keys(stage)
    calculation_stage = CalculationStage(stage.stage_type.value)
    theory_label = theory_display_name(stage.theory)
    stage_label = stage_display_name(stage)

    if calculation_stage not in theory_supported_stages(stage.theory):
        supported_stages = theory_supported_stages(stage.theory)
        if supported_stages:
            supported_text = ", ".join(
                stage_display_name(StageType.from_value(item.value))
                for item in sorted(supported_stages, key=lambda candidate: candidate.value)
            )
            suggestion = (
                f"Choose {supported_text} with {theory_label}, "
                f"or choose PBEsol for {stage_label}."
            )
        else:
            suggestion = "Choose PBEsol for this stage."

        raise CalculationValidationError(
            f"{theory_label} is not available for {stage_label} stages yet.",
            suggestion=suggestion,
        )

    supported_modifiers = _supported_modifiers_for_stage(stage.stage_type, stage.theory)
    if r2scan_standard.stage_job(stage) == r2scan_standard.PRE_RELAX:
        # The standard's PBEsol pre-relax (MP24PreRelaxMaker): BMD's spin
        # rule only, as on the standard's r2SCAN relaxation.
        supported_modifiers = frozenset({Modifier.SPIN_POLARIZED})
    unsupported_modifiers = stage.modifiers.difference(supported_modifiers)
    if unsupported_modifiers and stage.stage_type is StageType.PHONON_FORCES:
        modifier_text = ", ".join(
            modifier_display_name(modifier)
            for modifier in sorted(unsupported_modifiers, key=lambda item: item.value)
        )
        raise CalculationValidationError(
            f"{stage_label} is not available with {modifier_text}.",
            suggestion=PHONON_SUPPORTED_SCOPE_TEXT,
            diagnostic={
                "code": PHONON_UNSUPPORTED_MODIFIER_CODE,
                "modifiers": sorted(modifier.value for modifier in unsupported_modifiers),
            },
        )
    if unsupported_modifiers:
        modifier_text = ", ".join(
            modifier_display_name(modifier)
            for modifier in sorted(unsupported_modifiers, key=lambda item: item.value)
        )
        raise CalculationValidationError(
            f"{stage_label} with {theory_label} is not available with {modifier_text}.",
            suggestion=(
                "BMD applies no DFT+U or van der Waals correction to new calculations "
                "(one flat method); remove them from the advanced options."
                if unsupported_modifiers & NEW_CALCULATION_EXCLUDED_MODIFIERS
                else "Adjust the advanced options, or choose PBEsol for this stage."
            ),
        )

    _validate_dispersion_stage_support(stage)
    _validate_frozen_dft_u_option(stage)
    geometry_relaxation.validate_stage_options(stage)
    r2scan_standard.validate_stage_option(stage)
    validation_plans.validate_stage_option(stage)


def _validate_frozen_dft_u_option(stage: StageSpec) -> None:
    options = dict(stage.options or {})
    if DFT_U_OPTION_KEY not in options:
        return
    frozen = options[DFT_U_OPTION_KEY]
    if Modifier.DFT_U not in stage.modifiers:
        raise CalculationValidationError(
            "Frozen DFT+U parameters require the DFT+U advanced option on the same stage.",
            suggestion="Rebuild the calculation, then try again.",
        )
    if stage.theory is not Theory.PBE or stage.stage_type not in {StageType.RELAX, StageType.STATIC}:
        raise CalculationValidationError(
            "Frozen DFT+U parameters are only used on PBE Geometry Optimisation and Static Energy stages.",
            suggestion="Rebuild the calculation, then try again.",
        )
    species = frozen.get("species") if isinstance(frozen, dict) else None
    if (
        not isinstance(species, dict)
        or not species
        or not isinstance(frozen.get("LDAUTYPE"), int)
        or any(
            not isinstance(values, dict)
            or any(not isinstance(values.get(key), (int, float)) for key in ("L", "U", "J"))
            for values in species.values()
        )
    ):
        raise CalculationValidationError(
            "The frozen DFT+U parameters for this stage are malformed.",
            suggestion="Rebuild the calculation, then try again.",
        )


def _stage_dispersion_method(stage: StageSpec) -> str | None:
    if Modifier.DISPERSION not in stage.modifiers:
        return None
    return dispersion_method_from_options(stage.options)


def _validate_dispersion_stage_support(stage: StageSpec) -> None:
    has_dispersion_option = DISPERSION_OPTION_KEY in dict(stage.options or {})
    has_dispersion_modifier = Modifier.DISPERSION in stage.modifiers
    if has_dispersion_option and not has_dispersion_modifier:
        raise CalculationValidationError(
            "van der Waals correction options require the van der Waals correction advanced option.",
            suggestion="Enable van der Waals correction or remove the stage-local dispersion option.",
        )
    if not has_dispersion_modifier:
        return

    # Only records of earlier PBE runs carry a dispersion correction; a new
    # PBEsol stage refuses the modifier (decision A4, r2SCAN spec section 13.3).
    if stage.theory is not Theory.PBE:
        raise CalculationValidationError(
            "van der Waals correction is not applied to new calculations: the BMD standard is one flat method without empirical corrections.",
            suggestion="Remove van der Waals correction.",
        )
    # bmd-criterion: none - workflow-definition rule (which stages exist and in what order); judges no result
    if stage.stage_type not in _DISPERSION_STAGE_TYPES:
        raise CalculationValidationError(
            "van der Waals correction is applied only to PBE Geometry Optimisation, Static Energy and Phonon Force Calculation stages.",
            suggestion="Apply dispersion to the PBE precursor relax/static stages, not directly to DOS or Band Structure.",
        )
    try:
        _stage_dispersion_method(stage)
    except ValueError as exc:
        raise CalculationValidationError(
            str(exc),
            suggestion="Choose DFT-D3 or DFT-D3(BJ).",
        ) from exc


def _validate_dispersion_workflow_consistency(workflow: WorkflowSpec) -> None:
    # Phonon force stages are connected to the relax that produced their
    # structure: forces must include the same dispersion correction as the
    # relaxation, or the structure is not at a minimum of the force field.
    relax_static_types = _DISPERSION_STAGE_TYPES
    for previous_stage, current_stage in zip(workflow.stages, workflow.stages[1:]):
        if (
            previous_stage.stage_type not in relax_static_types
            or current_stage.stage_type not in relax_static_types
            or previous_stage.theory is not Theory.PBE
            or current_stage.theory is not Theory.PBE
        ):
            continue
        previous_method = _stage_dispersion_method(previous_stage)
        current_method = _stage_dispersion_method(current_stage)
        if previous_method == current_method:
            continue
        if previous_method or current_method:
            raise CalculationValidationError(
                "Use the same van der Waals correction across connected PBE relax/static stages.",
                suggestion=(
                    "Enable the same DFT-D3 or DFT-D3(BJ) option on each connected "
                    "Geometry Optimisation and Static Energy stage, or remove dispersion."
                ),
            )


def _supported_modifiers_for_stage(
    stage_type: StageType,
    theory: Theory,
) -> frozenset[Modifier]:
    if theory is Theory.PBESOL:
        # The semi-local base (r2SCAN spec section 13): spin, SOC on the
        # static, Gamma-only and ions-only as PBE had; no +U, no dispersion
        # (decision A4). The standard's marked pre-relax is narrowed further
        # in ``_validate_stage_support``.
        if stage_type is StageType.PHONON_FORCES:
            return frozenset(_PBESOL_PHONON_FORCE_MODIFIERS)
        supported = {Modifier.SPIN_POLARIZED, Modifier.GAMMA_ONLY}
        if stage_type is StageType.STATIC:
            supported.add(Modifier.SOC)
        if stage_type is StageType.RELAX:
            supported.add(Modifier.IONS_ONLY)
        # bmd-criterion: none - workflow-definition rule (which stages exist and in what order); judges no result
        if stage_type is StageType.BAND_STRUCTURE:
            supported.discard(Modifier.GAMMA_ONLY)
        return frozenset(supported)

    if theory is Theory.PBE:
        # Records of earlier runs (PBE is retired for new calculations).
        if stage_type is StageType.PHONON_FORCES:
            return frozenset(_PBE_PHONON_FORCE_MODIFIERS)
        supported = set(_ACTIVE_UI_MODIFIERS)
        if stage_type is StageType.STATIC:
            supported.add(Modifier.SOC)
        if stage_type is StageType.RELAX:
            supported.add(Modifier.IONS_ONLY)
        # bmd-criterion: none - workflow-definition rule (which stages exist and in what order); judges no result
        if stage_type in _TERMINAL_ANALYSIS_STAGES:
            supported.discard(Modifier.DISPERSION)
        # bmd-criterion: none - workflow-definition rule (which stages exist and in what order); judges no result
        if stage_type is StageType.BAND_STRUCTURE:
            supported.discard(Modifier.GAMMA_ONLY)
        return frozenset(supported)

    if theory is Theory.R2SCAN:
        # The r2SCAN standard: BMD's spin rule on every job, BMD's SOC
        # treatment on the r2SCAN static (spec section 4.3). No +U, no
        # dispersion (sections 4.1, 4.2), no Gamma-only (KSPACING meshes).
        if stage_type is StageType.STATIC:
            return frozenset({Modifier.SPIN_POLARIZED, Modifier.SOC})
        return frozenset({Modifier.SPIN_POLARIZED})

    if theory is Theory.HSE06:
        if stage_type is StageType.BAND_STRUCTURE:
            return frozenset(_HSE06_BAND_STRUCTURE_MODIFIERS)
        if stage_type is StageType.STATIC:
            return frozenset(_HSE06_STATIC_MODIFIERS)
        if stage_type is StageType.DOS:
            return frozenset(_HSE06_DOS_MODIFIERS)
        return frozenset(_HSE06_SINGLE_STAGE_MODIFIERS)

    return frozenset()


def workflow_result_stage_directory(workflow: WorkflowSpec) -> str | None:
    stage_directories = workflow_stage_directories(workflow)
    if not stage_directories:
        return None
    return stage_directories[-1]


def supported_combinations() -> tuple[CalculationSpec, ...]:
    return tuple(
        CalculationSpec(purpose=purpose, theory=theory, modifiers=modifiers)
        for purpose, theory, modifiers in _SUPPORTED_COMPATIBILITY_WORKFLOWS
    )


def supported_stage_modifier_combinations(
    stage_type: StageType | str,
    theory: Theory | str,
) -> tuple[frozenset[Modifier], ...]:
    """Return every complete stage-local modifier set accepted by the registry."""

    normalized_stage = StageType.from_value(stage_type)
    normalized_theory = Theory.from_value(theory)
    candidates = tuple(
        sorted(
            _supported_modifiers_for_stage(normalized_stage, normalized_theory),
            key=lambda modifier: modifier.value,
        )
    )
    supported: list[frozenset[Modifier]] = []
    for modifiers in _modifier_subsets(candidates):
        try:
            validate_stage_spec(
                StageSpec(
                    stage_type=normalized_stage,
                    theory=normalized_theory,
                    modifiers=modifiers,
                )
            )
        except CalculationValidationError:
            continue
        supported.append(modifiers)
    return tuple(supported)


def calculation_display_name(spec: CalculationSpec) -> str:
    normalized = CalculationSpec(
        purpose=spec.purpose,
        theory=spec.theory,
        modifiers=spec.modifiers,
        label=spec.label,
    )
    return _PURPOSE_DISPLAY_NAMES.get(
        normalized.purpose,
        normalized.purpose.value.replace("_", " ").title(),
    )


def stage_display_name(stage: StageSpec | StageType | str) -> str:
    stage_type = stage.stage_type if isinstance(stage, StageSpec) else StageType.from_value(stage)
    return _STAGE_DISPLAY_NAMES.get(
        stage_type,
        stage_type.value.replace("_", " ").title(),
    )


def workflow_display_name(workflow: WorkflowSpec) -> str:
    normalized = validate_workflow_spec(workflow)
    if normalized.label:
        return normalized.label

    compatible_spec = calculation_spec_from_workflow_spec(normalized)
    if compatible_spec is not None:
        return calculation_display_name(compatible_spec)

    stage_names = []
    for stage in normalized.stages:
        # The two passes of the BMD Standard Geometry Relaxation are one step.
        if geometry_relaxation.stage_protocol_pass(stage) == 2:
            continue
        name = stage_display_name(stage)
        if geometry_relaxation.stage_protocol_pass(stage) == 1:
            name = f"{name} (two passes)"
        stage_names.append(name)
    if len(stage_names) == 1:
        return stage_names[0]

    return " + ".join(stage_names)


def theory_display_name(theory: Theory | str) -> str:
    normalized = Theory.from_value(theory)
    return _THEORY_DISPLAY_NAMES.get(
        normalized,
        normalized.value.replace("_", " ").title(),
    )


def modifier_display_name(modifier: Modifier | str) -> str:
    normalized = Modifier.from_value(modifier)
    return _MODIFIER_DISPLAY_NAMES.get(
        normalized,
        normalized.value.replace("_", " ").title(),
    )


def calculation_form_options() -> dict:
    supported = supported_combinations()
    # Retired theories (PBE, r2SCAN spec section 13.3) stay in the table so
    # that records of earlier runs validate, but are never offered.
    visible_supported = [
        spec for spec in supported
        if not spec.modifiers.intersection(_UI_HIDDEN_MODIFIERS)
        and spec.theory not in RETIRED_THEORIES
    ]
    supported_purposes = {spec.purpose for spec in visible_supported}
    supported_theories = {spec.theory for spec in visible_supported}
    supported_modifiers = {
        modifier
        for spec in visible_supported
        for modifier in spec.modifiers
        if modifier not in _UI_HIDDEN_MODIFIERS
    }

    return {
        "purposes": [
            {
                "value": purpose.value,
                "label": _PURPOSE_DISPLAY_NAMES.get(
                    purpose,
                    purpose.value.replace("_", " ").title(),
                ),
                "description": _PURPOSE_DESCRIPTIONS.get(purpose, ""),
                "enabled": purpose in supported_purposes,
            }
            for purpose in Purpose
            if purpose in supported_purposes
        ],
        "theories": [
            {
                "value": theory.value,
                "label": theory_display_name(theory),
                "enabled": theory in supported_theories,
            }
            for theory in Theory
            if theory in supported_theories
        ],
        # The theories a Custom stage card offers: PBEsol (the semi-local
        # base, r2SCAN spec section 13), HSE06 and r2SCAN, whose stages are
        # Custom-buildable as the standard's own jobs. PBE is retired. Stage
        # combinations the registry does not support are refused at Build
        # with a message.
        "stage_theories": [
            {"value": theory.value, "label": theory_display_name(theory), "enabled": True}
            for theory in Theory
            if (theory in supported_theories or theory is Theory.R2SCAN)
            and theory not in RETIRED_THEORIES
        ],
        # The two-pass relaxation's pass markers (geometry_relaxation/1),
        # which a Custom PBEsol relaxation keeps (the PBEsol exceptions,
        # decision D1 as amended); the "geometry_relaxation" recipe is the
        # r2SCAN standard's pair since A2.
        "base_relaxation_pass_options": [
            geometry_relaxation.protocol_option(pass_number)[geometry_relaxation.PROTOCOL_OPTION_KEY]
            for pass_number in (1, 2)
        ],
        "modifiers": [
            {
                "value": modifier.value,
                "label": modifier_display_name(modifier),
                "enabled": modifier in supported_modifiers,
                "tooltip": (
                    _MODIFIER_TOOLTIPS.get(modifier, "")
                    if modifier in supported_modifiers
                    else _MODIFIER_TOOLTIPS.get(modifier, _UNIMPLEMENTED_TOOLTIP)
                ),
            }
            for modifier in _UI_MODIFIER_ORDER
            if modifier not in _UI_HIDDEN_MODIFIERS
            and modifier not in NEW_CALCULATION_EXCLUDED_MODIFIERS
        ],
        "stage_types": [
            {
                "value": stage_type.value,
                "label": stage_display_name(stage_type),
                "description": _STAGE_DESCRIPTIONS.get(stage_type, ""),
            }
            for stage_type in StageType
            if stage_type_is_executable(stage_type)
        ],
        "desired_outputs": list(_desired_output_options()),
        "recipes": list(_recommended_workflow_recipes()),
        "unsupported_new_calculation_combinations": (
            _unsupported_new_calculation_combinations()
        ),
    }


def _unsupported_new_calculation_combinations() -> list[dict]:
    # Imported lazily: the admission policy builds on this module.
    from backend.calculations.admission import (
        unsupported_new_calculation_combinations_payload,
    )

    return unsupported_new_calculation_combinations_payload()


def _theory_from_legacy_potcar(potcar_functional: str | None) -> Theory:
    if not potcar_functional:
        return Theory.PBE

    key = str(potcar_functional).strip().upper()
    try:
        return _LEGACY_POTCAR_THEORIES[key]
    except KeyError as exc:
        raise CalculationValidationError(
            f"Unsupported legacy POTCAR functional: {potcar_functional!r}"
        ) from exc


def _compatibility_key(spec: CalculationSpec) -> tuple[Purpose, Theory, frozenset[Modifier]]:
    return (spec.purpose, spec.theory, frozenset(spec.modifiers))


def _unsupported_combination_error(
    spec: CalculationSpec,
    key: tuple[Purpose, Theory, frozenset[Modifier]],
) -> CalculationValidationError:
    purpose, theory, modifiers = key
    theory_label = theory_display_name(theory)
    purpose_label = calculation_display_name(spec)
    supported_purposes = theory_supported_purposes(theory)
    combination = _format_combination(*key)

    if not supported_purposes:
        return CalculationValidationError(
            f"{theory_label} is not available in BMD Compute yet. Combination: {combination}.",
            suggestion="Choose PBEsol for this calculation.",
        )

    if purpose not in supported_purposes:
        supported_text = ", ".join(
            _PURPOSE_DISPLAY_NAMES.get(item, item.value.replace("_", " ").title())
            for item in sorted(supported_purposes, key=lambda item: item.value)
        )
        return CalculationValidationError(
            f"{theory_label} is currently supported for {supported_text} only. "
            f"{purpose_label} with {theory_label} is not available yet. "
            f"Combination: {combination}.",
            suggestion=(
                f"Choose {supported_text} with {theory_label}, "
                f"or choose PBEsol for {purpose_label}."
            ),
        )

    supported_modifiers = {
        candidate_modifier
        for (
            candidate_purpose,
            candidate_theory,
            candidate_modifiers,
        ) in _SUPPORTED_COMPATIBILITY_WORKFLOWS
        if candidate_purpose is purpose and candidate_theory is theory
        for candidate_modifier in candidate_modifiers
    }
    unsupported_modifiers = sorted(
        modifiers.difference(supported_modifiers),
        key=lambda modifier: modifier.value,
    )
    modifier_text = (
        ", ".join(modifier_display_name(modifier) for modifier in unsupported_modifiers)
        if unsupported_modifiers
        else "the selected advanced options"
    )
    return CalculationValidationError(
        f"{purpose_label} with {theory_label} is not available with {modifier_text}. "
        f"Combination: {combination}.",
        suggestion="Adjust the advanced options, or choose PBEsol for this calculation.",
    )


def _format_combination(
    purpose: Purpose,
    theory: Theory,
    modifiers: frozenset[Modifier],
) -> str:
    modifier_text = ",".join(sorted(modifier.value for modifier in modifiers)) or "none"
    return f"purpose={purpose.value}, theory={theory.value}, modifiers={modifier_text}"


__all__ = [
    "CalculationValidationError",
    "SUPPORTED_STAGE_OPTION_KEYS",
    "USER_STAGE_OPTION_KEYS",
    "validate_user_workflow_spec",
    "calculation_display_name",
    "BROWSER_HIDDEN_DESIRED_OUTPUTS",
    "desired_output_label",
    "canonical_custom_workflow_spec",
    "calculation_form_options",
    "calculation_result_stage_directory",
    "calculation_stage_directories",
    "calculation_spec_from_flow_spec",
    "calculation_spec_from_legacy",
    "calculation_spec_from_workflow_spec",
    "desired_output_from_workflow_spec",
    "desired_output_workflow_spec",
    "legacy_potcar_functional_from_spec",
    "legacy_workflow_from_spec",
    "modifier_display_name",
    "stage_display_name",
    "supported_combinations",
    "supported_stage_modifier_combinations",
    "theory_display_name",
    "validate_calculation_spec",
    "validate_stage_spec",
    "validate_workflow_spec",
    "workflow_display_name",
    "workflow_result_stage_directory",
    "workflow_spec_from_calculation_spec",
    "workflow_spec_from_flow_spec",
    "workflow_spec_from_legacy",
    "workflow_stage_directories",
]
