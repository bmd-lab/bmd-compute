from __future__ import annotations

from backend.calculations.models import (
    CalculationSpec,
    Modifier,
    Purpose,
    StageSpec,
    StageType,
    WorkflowSpec,
)
from backend.calculations.registry import (
    calculation_stage_directories,
    calculation_spec_from_workflow_spec,
    stage_display_name,
    theory_display_name,
    validate_calculation_spec,
    validate_workflow_spec,
    workflow_spec_from_calculation_spec,
    workflow_stage_directories,
)
from backend.calculations.structure_constraints import reject_unsupported_structure_constraints
from backend.workflow_summary import calculation_plan_from_spec
from backend.workflows import (
    build_band_structure_input_set_generator,
    build_dos_input_set_generator,
    build_relax_input_set_generator,
    build_static_input_set_generator,
    build_vasp_input_set_for_spec,
    frozen_dft_u_for_stage,
    validate_input_set_for_modifiers,
    vasp_executable_for_modifiers,
    apply_stage_artifact_incar_settings,
    apply_geometry_relaxation_incar_settings,
    build_phonon_force_input_set_generator_for_stage,
    dispersion_method_for_stage,
    workflow_stage_artifact_policies,
)


def preview_generated_inputs(
    structure,
    spec: CalculationSpec | WorkflowSpec,
    *,
    incar: dict | None = None,
    kpoints: dict | None = None,
    resources=None,
    potcar_functional: str = "PBE_64",
) -> dict:
    """
    Return template-friendly VASP input previews for a calculation.

    The preview uses the same input-set generator path as workflow construction,
    with POTCAR generation switched to symbol-only mode so POTCAR files are not
    read locally and no HPC resources are contacted.
    """

    reject_unsupported_structure_constraints(structure)
    if isinstance(spec, WorkflowSpec):
        workflow_spec = validate_workflow_spec(spec)
    else:
        calculation_spec = validate_calculation_spec(spec)
        workflow_spec = workflow_spec_from_calculation_spec(calculation_spec)

    if len(workflow_spec.stages) > 1:
        return _preview_workflow_inputs(
            structure,
            workflow_spec,
            incar=incar,
            kpoints=kpoints,
            resources=resources,
            potcar_functional=potcar_functional,
        )

    from backend.calculations.geometry_relaxation import (
        require_potcar_record_functional,
        stage_potcar_record,
    )
    from backend.calculations.potcar_symbol_set import workflow_potcar_symbol_set

    calculation_spec = calculation_spec_from_workflow_spec(workflow_spec)
    # A stage with a frozen POTCAR record is previewed exactly as the
    # workflow builder generates it, never through the legacy single-calculation
    # builders.
    if calculation_spec is None or stage_potcar_record(workflow_spec.stages[0]) is not None:
        require_potcar_record_functional(workflow_spec, potcar_functional)
        input_set = _input_set_for_stage(
            structure,
            workflow_spec.stages[0],
            incar=incar,
            kpoints=kpoints,
            resources=resources,
            potcar_functional=potcar_functional,
            potcar_symbol_set=workflow_potcar_symbol_set(workflow_spec),
            workflow=workflow_spec,
            index=0,
        )
        validate_input_set_for_modifiers(
            input_set,
            spec=_calculation_spec_for_stage(workflow_spec.stages[0]),
        )
        return {
            "incar": _input_text(input_set.incar),
            "kpoints": _input_text(input_set.kpoints),
            "poscar": _input_text(input_set.poscar),
            "vasp_executable": vasp_executable_for_modifiers(
                workflow_spec.stages[0].modifiers
            ),
        }

    input_set = build_vasp_input_set_for_spec(
        structure,
        calculation_spec,
        incar=incar,
        kpoints=kpoints,
        resources=resources,
        potcar_functional=potcar_functional,
    )

    return {
        "incar": _input_text(input_set.incar),
        "kpoints": _input_text(input_set.kpoints),
        "poscar": _input_text(input_set.poscar),
        "vasp_executable": vasp_executable_for_modifiers(calculation_spec.modifiers),
    }


def generated_input_stage_previews(
    structure,
    spec: CalculationSpec | WorkflowSpec,
    *,
    incar: dict | None = None,
    kpoints: dict | None = None,
    resources=None,
    potcar_functional: str = "PBE_64",
) -> tuple[dict, ...]:
    reject_unsupported_structure_constraints(structure)
    if isinstance(spec, WorkflowSpec):
        workflow_spec = validate_workflow_spec(spec)
    else:
        calculation_spec = validate_calculation_spec(spec)
        workflow_spec = workflow_spec_from_calculation_spec(calculation_spec)

    from backend.calculations.geometry_relaxation import require_potcar_record_functional

    require_potcar_record_functional(workflow_spec, potcar_functional)
    from backend.calculations.potcar_symbol_set import workflow_potcar_symbol_set

    symbol_set = workflow_potcar_symbol_set(workflow_spec)
    stage_directories = workflow_stage_directories(workflow_spec)
    stage_artifacts = workflow_stage_artifact_policies(workflow_spec)
    stage_previews = []

    for index, stage in enumerate(workflow_spec.stages):
        phonon_plan = None
        if stage.stage_type is StageType.PHONON_FORCES:
            # The force-calculation preview shows the first Phonopy-displaced
            # supercell of the submitted structure.
            phonon_plan, first_displaced = phonon_stage_plan_payload(
                structure,
                workflow_spec,
                index,
            )
            input_set = build_phonon_force_input_set_generator_for_stage(
                stage,
                potcar_functional=potcar_functional,
                potcar_symbol_set=symbol_set,
            ).get_input_set(first_displaced, potcar_spec=True)
        else:
            input_set = _input_set_for_stage(
                structure,
                stage,
                incar=incar,
                kpoints=kpoints,
                resources=resources,
                potcar_functional=potcar_functional,
                potcar_symbol_set=symbol_set,
                artifact_policy=stage_artifacts[index],
                workflow=workflow_spec,
                index=index,
            )
            validate_input_set_for_modifiers(
                input_set,
                spec=_calculation_spec_for_stage(stage),
            )
        stage_previews.append(
            {
                "index": index + 1,
                "directory": stage_directories[index] if stage_directories else None,
                "label": stage_display_name(stage),
                "theory_label": theory_display_name(stage.theory),
                "vasp_executable": vasp_executable_for_modifiers(stage.modifiers),
                "artifact_policy": stage_artifacts[index],
                "stage_spec": stage,
                "input_set": input_set,
                "phonon_plan": phonon_plan,
            }
        )

    return tuple(stage_previews)


def _preview_workflow_inputs(
    structure,
    workflow_spec: WorkflowSpec,
    *,
    incar: dict | None,
    kpoints: dict | None,
    resources,
    potcar_functional: str,
) -> dict:
    stage_previews = generated_input_stage_previews(
        structure,
        workflow_spec,
        incar=incar,
        kpoints=kpoints,
        resources=resources,
        potcar_functional=potcar_functional,
    )

    preview = {
        "incar": _combined_stage_input_text(stage_previews, "incar"),
        "kpoints": _combined_stage_input_text(stage_previews, "kpoints"),
        "poscar": _combined_stage_input_text(stage_previews, "poscar"),
        "vasp_executables": [
            {
                "stage": stage["index"],
                "label": stage["label"],
                "executable": stage["vasp_executable"],
            }
            for stage in stage_previews
        ],
    }
    phonon_plans = [
        {"stage": stage["index"], "label": stage["label"], **stage["phonon_plan"]}
        for stage in stage_previews
        if stage.get("phonon_plan") is not None
    ]
    if phonon_plans:
        preview["phonon_plans"] = phonon_plans
    return preview


def phonon_stage_plan_payload(structure, workflow: WorkflowSpec, index: int):
    """Planning preview of a phonon force stage, plus the stage list it runs.

    Supercell and displacements come from atomate2/Phonopy
    (``backend.phonons.workflow.phonon_planning_preview``); nothing here
    re-implements Phonopy planning. Returns ``(plan, first_displaced_supercell)``.
    """

    from backend.phonons.workflow import PHONON_JOB_NAMES, phonon_planning_preview

    plan = phonon_planning_preview(structure)
    first_displaced = plan.pop("first_displaced_supercell")
    precursor = workflow.stages[index - 1] if index > 0 else None
    plan["stages"] = [
        {
            "name": "relax (preceding stage)",
            "description": (
                f"{stage_display_name(precursor)} ({theory_display_name(precursor.theory)}) "
                "(final pass of the BMD Standard Geometry Relaxation; the forces use its POTCARs and the common settings)"
            )
            if precursor is not None
            else "",
        },
        {"name": PHONON_JOB_NAMES[0], "description": "atomate2/Phonopy automatic supercell"},
        {"name": PHONON_JOB_NAMES[1], "description": "Phonopy finite displacements"},
        {
            "name": PHONON_JOB_NAMES[2],
            "description": (
                f"{plan['displacement_count']} VASP force calculation(s) on "
                f"{plan['supercell_atom_count']}-atom supercells"
            ),
        },
        {
            "name": PHONON_JOB_NAMES[3],
            "description": "Phonopy force constants, band structure (seekpath) and DOS",
        },
    ]
    return plan, first_displaced


def _input_set_for_stage(
    structure,
    stage: StageSpec,
    *,
    incar: dict | None,
    kpoints,
    resources,
    potcar_functional: str,
    potcar_symbol_set: str = "atomate2",
    artifact_policy: dict | None = None,
    workflow: WorkflowSpec | None = None,
    index: int | None = None,
):
    from backend.calculations import r2scan_standard
    from backend.calculations.resources import ncore_for_execution_resources, stage_allows_automatic_ncore

    if r2scan_standard.implicit_job(stage) is not None:
        # The r2SCAN standard's job: the same generator the run uses. With no
        # previous job here, KSPACING shows MP24's value for an unknown gap
        # (0.22); at run time jobs 2 and 3 take it from the previous gap.
        generator = r2scan_standard.input_set_generator(
            stage,
            ncore=(
                ncore_for_execution_resources(resources)
                if stage_allows_automatic_ncore(stage.stage_type)
                else None
            ),
            magmom_structure=structure,
        )
        return generator.get_input_set(structure, potcar_spec=True)

    user_incar = dict(incar or {})
    user_incar.update(dict(stage.options or {}).get("incar") or {})
    user_incar = apply_stage_artifact_incar_settings(
        user_incar,
        artifact_policy=artifact_policy,
    )
    if workflow is not None and index is not None:
        user_incar = apply_geometry_relaxation_incar_settings(
            user_incar,
            workflow=workflow,
            index=index,
        )
    stage_kpoints = dict(stage.options or {}).get("kpoints", kpoints)
    spin_polarized = Modifier.SPIN_POLARIZED in stage.modifiers

    if stage.stage_type is StageType.RELAX:
        generator = build_relax_input_set_generator(
            structure,
            isif=2 if Modifier.IONS_ONLY in stage.modifiers else None,
            theory=stage.theory,
            spin_polarized=spin_polarized,
            modifiers=stage.modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=stage_kpoints,
            potcar_functional=potcar_functional,
            potcar_symbol_set=potcar_symbol_set,
            dispersion_method=dispersion_method_for_stage(stage),
            frozen_dft_u=frozen_dft_u_for_stage(stage),
        )
    elif stage.stage_type is StageType.STATIC:
        generator = build_static_input_set_generator(
            structure,
            intent="final",
            theory=stage.theory,
            spin_polarized=spin_polarized,
            modifiers=stage.modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=stage_kpoints,
            potcar_functional=potcar_functional,
            potcar_symbol_set=potcar_symbol_set,
            dispersion_method=dispersion_method_for_stage(stage),
            frozen_dft_u=frozen_dft_u_for_stage(stage),
        )
    elif stage.stage_type is StageType.DOS:
        generator = build_dos_input_set_generator(
            structure,
            theory=stage.theory,
            spin_polarized=spin_polarized,
            modifiers=stage.modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=stage_kpoints,
            potcar_functional=potcar_functional,
            potcar_symbol_set=potcar_symbol_set,
        )
    # bmd-criterion: none - input validation or input generation before any VASP run; judges no result
    elif stage.stage_type is StageType.BAND_STRUCTURE:
        generator = build_band_structure_input_set_generator(
            structure,
            theory=stage.theory,
            spin_polarized=spin_polarized,
            modifiers=stage.modifiers,
            resources=resources,
            incar=user_incar,
            kpoints=stage_kpoints,
            potcar_functional=potcar_functional,
            potcar_symbol_set=potcar_symbol_set,
        )
    else:
        raise ValueError(f"Unsupported stage type: {stage.stage_type.value}")

    return generator.get_input_set(structure, potcar_spec=True)


def _calculation_spec_for_stage(stage: StageSpec) -> CalculationSpec:
    purposes = {
        StageType.RELAX: Purpose.RELAX,
        StageType.STATIC: Purpose.STATIC,
        StageType.DOS: Purpose.DOS,
        StageType.BAND_STRUCTURE: Purpose.BAND_STRUCTURE,
    }
    return CalculationSpec(
        purposes[stage.stage_type],
        stage.theory,
        stage.modifiers,
        stage.label,
    )


def _preview_relax_static_inputs(
    structure,
    spec: CalculationSpec,
    *,
    incar: dict | None,
    kpoints: dict | None,
    resources,
    potcar_functional: str,
) -> dict:
    calculation_modifiers = spec.modifiers
    spin_polarized = Modifier.SPIN_POLARIZED in calculation_modifiers
    relax_generator = build_relax_input_set_generator(
        structure,
        theory=spec.theory,
        spin_polarized=spin_polarized,
        modifiers=calculation_modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
    )
    static_generator = build_static_input_set_generator(
        structure,
        intent="final",
        theory=spec.theory,
        spin_polarized=spin_polarized,
        modifiers=calculation_modifiers,
        resources=resources,
        incar=incar,
        kpoints=kpoints,
        potcar_functional=potcar_functional,
    )

    stage_directories = calculation_stage_directories(spec)
    stage_labels = calculation_plan_from_spec(spec)
    theory_label = theory_display_name(spec.theory)
    stage_previews = [
        {
            "index": 1,
            "directory": stage_directories[0],
            "label": stage_labels[0],
            "theory_label": theory_label,
            "vasp_executable": vasp_executable_for_modifiers(spec.modifiers),
            "input_set": relax_generator.get_input_set(structure, potcar_spec=True),
        },
        {
            "index": 2,
            "directory": stage_directories[1],
            "label": stage_labels[1],
            "theory_label": theory_label,
            "vasp_executable": vasp_executable_for_modifiers(spec.modifiers),
            "input_set": static_generator.get_input_set(structure, potcar_spec=True),
        },
    ]
    validate_input_set_for_modifiers(stage_previews[-1]["input_set"], spec=spec)

    return {
        "incar": _combined_stage_input_text(stage_previews, "incar", theory_label),
        "kpoints": _combined_stage_input_text(stage_previews, "kpoints", theory_label),
        "poscar": _combined_stage_input_text(stage_previews, "poscar", theory_label),
        "vasp_executables": [
            {
                "stage": stage["index"],
                "label": stage["label"],
                "executable": stage["vasp_executable"],
            }
            for stage in stage_previews
        ],
    }


def _combined_stage_input_text(
    stage_previews: list[dict],
    key: str,
    theory_label: str | None = None,
) -> str:
    sections = []
    for stage in stage_previews:
        label = stage["label"]
        stage_theory_label = stage.get("theory_label") or theory_label
        header = [
            f"# Stage {stage['index']} - {label} ({stage_theory_label})",
            f"# VASP executable - {stage['vasp_executable']}",
        ]
        if key == "incar" and _is_hse_band_structure_preview(stage):
            from backend.calculations.hse_band_sigma import preview_note

            header.append(preview_note(stage["index"] - 1))
        sections.append("\n".join([*header, _input_text(getattr(stage["input_set"], key))]))

    return "\n\n".join(sections)


def _is_hse_band_structure_preview(stage: dict) -> bool:
    spec = stage.get("stage_spec")
    return (
        getattr(getattr(spec, "stage_type", None), "value", None) == "band_structure"
        and getattr(getattr(spec, "theory", None), "value", None) == "hse06"
    )


def _input_text(input_object) -> str:
    return str(input_object).rstrip()


__all__ = [
    "generated_input_stage_previews",
    "phonon_stage_plan_payload",
    "preview_generated_inputs",
]
