"""Executable phonon workflows (Milestone A).

Construction, admission and planning preview of the ``phonons`` Desired Output
and of Custom workflows with a ``PHONON_FORCES`` stage. Execution with fake
VASP is covered in ``test_phonon_end_to_end_fake.py`` and the Jobflow
replacement-directory handling in ``test_execution_nested_directories.py``.
Nothing here contacts POWER.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from starlette.requests import Request

pytest.importorskip("phonopy")
pytest.importorskip("seekpath")

import main
import test_automatic_soc as soc_cases
from backend.calculations.admission import (
    PHONONS_UNSUPPORTED_TREATMENT_CODE,
    require_admissible_new_calculation,
)
from backend.calculations.default_treatments import (
    PHONONS_EXCLUDED_TREATMENT_CODE,
    _apply_dispersion,
)
from backend.calculations.dispersion import dispersion_option_payload
from backend.calculations.models import Modifier, StageSpec, StageType, Theory, WorkflowSpec
from backend.calculations.registry import (
    PHONON_UNSUPPORTED_MODIFIER_CODE,
    CalculationValidationError,
    calculation_form_options,
    desired_output_from_workflow_spec,
    desired_output_workflow_spec,
    supported_stage_modifier_combinations,
    validate_workflow_spec,
    workflow_stage_directories,
)
from backend.calculations.stage_materialization import (
    NON_EXECUTABLE_STAGE_TYPES,
    StageMaterialization,
    stage_materialization,
    stage_type_is_executable,
)
from backend.parser import parse_structure
from backend.phonons import build_displacement_plan
from backend.phonons.workflow import (
    PHONON_DISPLACEMENT_ANGSTROM,
    PHONON_JOB_NAMES,
    PHONON_SYMPREC,
    phonon_planning_preview,
)
from backend.workflows import build_atomate2_flow_for_workflow_spec


SI_POSCAR = """Si
5.43
0.0 0.5 0.5
0.5 0.0 0.5
0.5 0.5 0.0
Si
2
direct
0.0 0.0 0.0
0.25 0.25 0.25
"""
FE_POSCAR = """Fe
2.86
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Fe
2
direct
0.0 0.0 0.0
0.5 0.5 0.5
"""
NIO_POSCAR = """NiO
4.17
0.0 0.5 0.5
0.5 0.0 0.5
0.5 0.5 0.0
Ni O
1 1
direct
0.0 0.0 0.0
0.5 0.5 0.5
"""
PHONONS = WorkflowSpec(
    [StageSpec(StageType.RELAX, Theory.PBESOL), StageSpec(StageType.PHONON_FORCES, Theory.PBESOL)]
)


def si():
    return parse_structure(SI_POSCAR, "poscar")


def quiet(callable_, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return callable_(*args, **kwargs)


def browser_build(structure, *, workflow="phonons", workflow_spec=None):
    request = Request({"type": "http", "method": "POST", "path": "/build-workflow", "headers": []})
    return quiet(
        main.build_workflow,
        request,
        structure=structure,
        fmt="poscar",
        purpose=None,
        theory=None,
        modifiers=None,
        cpus=None,
        memory_gb=None,
        walltime=None,
        queue=None,
        workflow_spec_json=json.dumps(workflow_spec.to_dict()) if workflow_spec is not None else None,
        workflow=workflow,
        method=None,
    )


def plan(structure=SI_POSCAR, **kwargs):
    return quiet(main.plan_calculation_request, structure_text=structure, fmt="poscar", **kwargs)


def with_dispersion(stage: StageSpec) -> StageSpec:
    return StageSpec(
        stage.stage_type,
        stage.theory,
        {*stage.modifiers, Modifier.DISPERSION},
        options=dispersion_option_payload("dftd3"),
    )


# --- 1. construction ------------------------------------------------------------------


def test_phonons_desired_output_is_a_pbesol_relax_followed_by_phonon_forces():
    # Phonon workflow 4 (r2SCAN spec section 13, 1 Jan 2027); workflows 1-3 ran PBE.
    workflow = desired_output_workflow_spec("phonons")
    # The BMD Standard Geometry Relaxation (two passes), then the forces.
    assert [(stage.stage_type, stage.theory, stage.modifiers) for stage in workflow.stages] == [
        (StageType.RELAX, Theory.PBESOL, frozenset()),
        (StageType.RELAX, Theory.PBESOL, frozenset()),
        (StageType.PHONON_FORCES, Theory.PBESOL, frozenset()),
    ]
    assert [stage.options.get("geometry_relaxation", {}).get("pass") for stage in workflow.stages] == [1, 2, None]
    assert desired_output_from_workflow_spec(workflow) == "phonons"
    assert workflow_stage_directories(workflow) == ("stage_01", "stage_02", "stage_03")
    options = calculation_form_options()
    assert "phonons" in [item["value"] for item in options["desired_outputs"]]
    assert "phonon_forces" in [item["value"] for item in options["stage_types"]]


def test_phonon_force_stage_is_executable_and_still_a_derived_task_set():
    assert NON_EXECUTABLE_STAGE_TYPES == frozenset()
    assert stage_type_is_executable(StageType.PHONON_FORCES)
    assert stage_materialization(StageType.PHONON_FORCES) is StageMaterialization.DERIVED_TASK_SET


def test_si_phonon_workflow_uses_atomate2_phonon_maker_with_bmd_settings():
    from backend.config import DEFAULT_RESOURCES

    resources = DEFAULT_RESOURCES
    flow = quiet(build_atomate2_flow_for_workflow_spec, si(), PHONONS, label="si", resources=resources)

    relax, phonon = flow.jobs
    assert flow.name == "si_phonons"
    assert flow.metadata["bmd_stage_directories"] == ("stage_01", "stage_02")
    assert phonon.name == "stage_02"
    assert [job.name for job in phonon.jobs] == list(PHONON_JOB_NAMES)

    jobs = {job.name: job for job in phonon.jobs}
    displacements = jobs["generate_phonon_displacements"].function_kwargs
    assert displacements["displacement"] == PHONON_DISPLACEMENT_ANGSTROM == 0.01
    assert displacements["symprec"] == PHONON_SYMPREC == 1e-5
    assert displacements["kpath_scheme"] == "seekpath"
    assert displacements["use_symmetrized_structure"] is None
    supercell = jobs["get_supercell_size"].function_kwargs
    assert supercell["min_length"] == 10.0
    assert supercell["prefer_90_degrees"] is True
    analysis = jobs["generate_frequencies_eigenvectors"].function_kwargs
    assert analysis["born"] is None and analysis["epsilon_static"] is None
    assert analysis["total_dft_energy"] is None
    assert analysis["store_force_constants"] is True
    assert analysis["create_force_constants_file"] is True

    force_maker = jobs["run_phonon_displacements"].function_kwargs["phonon_maker"]
    assert type(force_maker).__name__ == "PhononDisplacementMaker"
    force_incar = force_maker.input_set_generator.user_incar_settings
    # Phonon workflow v3: the common settings (v1.11.0, v2: the relaxation's
    # cutoff, 700 eV for this unrecorded workflow).
    assert force_incar["ENCUT"] == 680
    assert force_incar["ENAUG"] == 1360
    assert force_incar["LORBIT"] == 11
    assert force_incar["EDIFF"] == 1e-7
    assert force_incar["ISPIN"] == 1
    assert force_incar["GGA"] == "PS"  # PBEsol (workflow 4); workflows 1-3 removed GGA (PBE)
    assert force_incar["LMIXTAU"] is None
    # Single-point Gaussian-smeared forces, overriding atomate2 0.1.5's
    # IBRION=2/ISIF=3 and StaticSetGenerator's ISMEAR=-5.
    assert force_incar["ISMEAR"] == 0
    assert force_incar["SIGMA"] == 0.2
    assert force_incar["IBRION"] == -1
    assert force_incar["NSW"] == 0
    assert force_incar["ISIF"] is None
    assert "NCORE" not in force_incar
    assert force_maker.input_set_generator.auto_ispin is False
    assert force_maker.input_set_generator.vdw is None
    assert force_maker.stop_children_kwargs == relax.maker.stop_children_kwargs

    relax_incar = relax.maker.input_set_generator.user_incar_settings
    assert relax_incar["ENCUT"] == 680  # same cutoff as the force calculations (v1.11.0: 700)
    assert relax_incar["EDIFF"] == 1e-7
    assert relax_incar["EDIFFG"] == -1e-3
    assert "NCORE" in relax_incar  # relax keeps the existing BMD resource policy


# --- 2. relax -> phonons ---------------------------------------------------------------


def test_relaxed_structure_feeds_every_phonon_job():
    flow = quiet(build_atomate2_flow_for_workflow_spec, si(), PHONONS, label="si")
    relax, phonon = flow.jobs
    jobs = {job.name: job for job in phonon.jobs}
    for name in ("get_supercell_size", "generate_phonon_displacements", "generate_frequencies_eigenvectors"):
        structure = jobs[name].function_kwargs["structure"]
        assert structure.uuid == relax.uuid, name
        assert structure.attributes == (("a", "structure"),), name
    run = jobs["run_phonon_displacements"].function_kwargs
    assert run["structure"].uuid == relax.uuid
    assert run["prev_dir"] is None  # no WAVECAR/CHGCAR from the relaxed cell
    assert run["displacements"].uuid == jobs["generate_phonon_displacements"].uuid
    assert run["supercell_matrix"].uuid == jobs["get_supercell_size"].uuid


def test_a_workflow_without_records_rebuilds_at_the_common_cutoff_with_its_own_convergence():
    # History: up to v1.11.0 (feb3628) this was
    # test_historical_precursor_relax_settings_apply_only_to_the_relax_before_phonons:
    # an unrecorded workflow rebuilt at ENCUT 580, and the relax before
    # phonons at the precursor cutoff 700 (PHONON_PRECURSOR_RELAX_INCAR,
    # removed). Every stage now rebuilds at the common settings (Lee Burton,
    # 28 Dec 2026); a rebuild is a preview only, since stored submissions run
    # the runtime package shipped with them.
    historical = WorkflowSpec([StageSpec(StageType.RELAX, Theory.PBE), StageSpec(StageType.RELAX, Theory.PBE)])
    flow = quiet(build_atomate2_flow_for_workflow_spec, si(), historical, label="si")
    for job in flow.jobs:
        settings = job.maker.input_set_generator.user_incar_settings
        assert (settings["ENCUT"], settings["ENAUG"], settings["LORBIT"]) == (680, 1360, 11)
        assert settings["EDIFF"] == 1e-6
        assert settings["EDIFFG"] == -0.01
    flow = quiet(build_atomate2_flow_for_workflow_spec, si(), PHONONS, label="si")
    assert flow.jobs[0].maker.input_set_generator.user_incar_settings["ENCUT"] == 680


# --- 3. deterministic displacements ------------------------------------------------------


def test_si_displacements_are_deterministic_and_match_the_bmd_plan():
    first = quiet(phonon_planning_preview, si())
    second = quiet(phonon_planning_preview, si())
    assert first["supercell_matrix"] == second["supercell_matrix"]
    assert first["displacement_count"] == second["displacement_count"] == 1
    assert first["first_displaced_supercell"] == second["first_displaced_supercell"]
    assert first["supercell_atom_count"] == 2 * round(abs(np.linalg.det(first["supercell_matrix"])))

    # Independent cross-check with the BMD displacement plan (same Phonopy,
    # same amplitude and symprec, same supercell matrix).
    bmd_plan = build_displacement_plan(si(), supercell_matrix=first["supercell_matrix"])
    assert bmd_plan.task_count == first["displacement_count"]
    assert bmd_plan.supercell_natom == first["supercell_atom_count"]
    supercell = bmd_plan.to_dict()["supercell"]
    reference = np.array(supercell["coords"], dtype=float)
    displaced = first["first_displaced_supercell"].cart_coords
    delta = displaced - reference
    task = bmd_plan.tasks[0]
    moved = np.flatnonzero(np.linalg.norm(delta, axis=1) > 1e-8)
    assert moved.tolist() == [task.atom_index]
    assert np.allclose(delta[task.atom_index], task.displacement, atol=1e-10)
    assert np.isclose(np.linalg.norm(task.displacement), 0.01)


# --- 5. admission -----------------------------------------------------------------------


def test_non_magnetic_pbesol_phonons_are_admitted_with_a_planning_preview():
    resolved = plan(desired_output="phonons")
    assert resolved.workflow_spec.recipe == "phonons"
    assert [(stage.stage_type, stage.theory, stage.modifiers) for stage in resolved.workflow_spec.stages] == [
        (StageType.RELAX, Theory.PBESOL, frozenset()),
        (StageType.RELAX, Theory.PBESOL, frozenset()),
        (StageType.PHONON_FORCES, Theory.PBESOL, frozenset()),
    ]
    (phonon_plan,) = resolved.generated_inputs["phonon_plans"]
    assert phonon_plan["stage"] == 3
    # 10 A minimum image length: the 2x2x2 conventional cell (10.86 A cube).
    assert phonon_plan["supercell_matrix"] == [[-2, 2, 2], [2, -2, 2], [2, 2, -2]]
    assert phonon_plan["supercell_atom_count"] == 64
    assert phonon_plan["settings"]["supercell"]["min_length_angstrom"] == 10.0
    assert phonon_plan["displacement_count"] == 1
    assert phonon_plan["settings"]["displacement_angstrom"] == 0.01
    assert phonon_plan["settings"]["born_maker"] is None
    assert [item["name"] for item in phonon_plan["stages"]][1:] == list(PHONON_JOB_NAMES)
    incar = resolved.generated_inputs["incar"]
    # Forces and relaxation run at the common 680 eV (v1.11.0: the adaptive
    # geometry convergence's probe cutoff, 850 eV with the SYNTHETIC test
    # metadata, and 550 eV for the relaxation).
    assert "# Stage 3 - Phonon Force Calculations (PBEsol)" in incar  # v2.0.0: (PBE)
    forces = incar.split("# Stage 3")[1]
    final_pass = incar.split("# Stage 3")[0].split("# Stage 2")[1]
    assert "ENCUT = 680.0" in forces
    assert "NCORE" not in forces
    assert "EDIFFG = -0.001" in final_pass
    assert "ENCUT = 680" in final_pass


def test_planned_force_incar_is_single_point_gaussian_for_the_64_atom_si_cell():
    # Regression: the first live plan showed ISMEAR=-5, IBRION=2, ISIF=3. For
    # the 64-atom Si supercell the k-mesh is 2x2x2, so pymatgen does not fall
    # back from tetrahedron smearing; the BMD amendments must set it.
    from pymatgen.io.vasp.inputs import Incar

    resolved = plan(desired_output="phonons")
    sections = resolved.generated_inputs["incar"].split("# Stage ")[1:]
    force = Incar.from_str("\n".join(line for line in sections[2].splitlines()[1:] if not line.startswith("#")))
    assert force["ISMEAR"] == 0
    assert force["SIGMA"] == 0.2
    assert force["IBRION"] == -1
    assert force["NSW"] == 0
    assert "ISIF" not in force
    assert force["ENCUT"] == 680  # the common settings (v1.11.0: the probe cutoff, 850)
    assert force["EDIFF"] == 1e-7
    assert force["LREAL"] is False
    assert force["ISPIN"] == 1
    assert str(force["GGA"]).upper() == "PS"
    for absent in ("NCORE", "IVDW"):
        assert absent not in force
    assert "Gamma\n2 2 2" in resolved.generated_inputs["kpoints"].split("# Stage 3")[1]


def test_no_dispersion_reaches_pbesol_phonons():
    # r2SCAN spec section 13: no van der Waals correction on any PBEsol stage. Until
    # v3.0.0 the PBE phonon relaxation and forces took automatic D3(BJ), matched on both.
    with pytest.raises(CalculationValidationError):
        validate_workflow_spec(WorkflowSpec([with_dispersion(stage) for stage in PHONONS.stages]))
    stages, treatment = _apply_dispersion(PHONONS.stages)
    assert not any(Modifier.DISPERSION in stage.modifiers for stage in stages)
    assert treatment is None


def test_a_pbe_d3_phonon_record_stays_readable_but_is_not_admitted():
    pbe = WorkflowSpec([with_dispersion(StageSpec(StageType.RELAX, Theory.PBE)),
                        with_dispersion(StageSpec(StageType.PHONON_FORCES, Theory.PBE))])
    validate_workflow_spec(pbe)
    with pytest.raises(CalculationValidationError) as excinfo:
        require_admissible_new_calculation(pbe)
    assert excinfo.value.diagnostic["code"] == "retired_theory_for_new_calculations"


@pytest.mark.parametrize("factory", ["graphite", "dry_ice_co2"], ids=["2D", "0D"])
def test_layered_and_molecular_pbesol_phonon_plans_carry_no_d3_and_show_the_limitation(factory):
    # r2SCAN spec section 13.1 note (1 Jan 2027): section 4.2 applies to PBEsol
    # phonons, so automatic D3(BJ) no longer reaches them (v2.0.0: IVDW = 12 on
    # the PBE relaxation and forces of 2D and 0D structures).
    from pymatgen.io.vasp import Poscar

    import test_dispersion_molecular_solids as molecular

    response = browser_build(Poscar(getattr(molecular, factory)()).get_str())
    assert response.status_code == 200
    assert [stage["theory"] for stage in response.context["selected_workflow"]["stages"]] == ["pbesol"] * 3
    assert all(stage["modifiers"] == [] for stage in response.context["selected_workflow"]["stages"])
    assert "IVDW" not in response.context["generated_inputs"]["incar"]
    cards = [
        consideration
        for consideration in response.context["method_considerations"]["considerations"]
        if consideration["id"] in main.R2SCAN_DISPERSION_LIMITATION_CONSIDERATION_IDS
    ]
    assert len(cards) == 1
    assert cards[0]["presentation"] == "limitation"
    assert cards[0]["browser_display_name"] == main.R2SCAN_DISPERSION_LIMITATION_TITLE


# --- 6. rejections ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("structure", "triggered"),
    [
        (FE_POSCAR, "Spin Polarised"),
        (soc_cases.BI_POSCAR, "Spin-Orbit Coupling (SOC)"),
        (NIO_POSCAR, "DFT+U"),
    ],
    ids=["magnetic", "soc", "dft_u"],
)
def test_phonons_desired_output_rejects_structures_needing_excluded_treatments(structure, triggered):
    with pytest.raises(CalculationValidationError) as excinfo:
        plan(structure, desired_output="phonons")
    assert excinfo.value.diagnostic["code"] == PHONONS_EXCLUDED_TREATMENT_CODE
    assert triggered in excinfo.value.diagnostic["triggered_treatments"]


@pytest.mark.parametrize("modifier", [Modifier.SPIN_POLARIZED, Modifier.SOC, Modifier.DFT_U, Modifier.GAMMA_ONLY])
def test_phonon_force_stage_rejects_unsupported_modifiers(modifier):
    stage = StageSpec(StageType.PHONON_FORCES, Theory.PBESOL, {modifier})
    with pytest.raises(CalculationValidationError) as excinfo:
        validate_workflow_spec(WorkflowSpec([PHONONS.stages[0], stage]))
    assert excinfo.value.diagnostic["code"] == PHONON_UNSUPPORTED_MODIFIER_CODE
    assert supported_stage_modifier_combinations(StageType.PHONON_FORCES, Theory.PBESOL) == (frozenset(),)


@pytest.mark.parametrize("modifier", [Modifier.SPIN_POLARIZED, Modifier.DFT_U])
def test_magnetic_or_dft_u_relax_cannot_feed_phonons(modifier):
    workflow = WorkflowSpec(
        [StageSpec(StageType.RELAX, Theory.PBESOL, {modifier}), PHONONS.stages[1]]
    )
    with pytest.raises(CalculationValidationError) as excinfo:
        require_admissible_new_calculation(workflow)
    if modifier is Modifier.DFT_U:
        # r2SCAN spec section 13 (A4): no PBEsol stage takes +U, so the stage
        # itself is refused before the phonon check (v2.0.0: PBE+U reached it).
        assert excinfo.value.diagnostic is None
        assert str(excinfo.value) == "Geometry Optimisation with PBEsol is not available with DFT+U."
    else:
        assert excinfo.value.diagnostic["code"] == PHONONS_UNSUPPORTED_TREATMENT_CODE
    response = browser_build(SI_POSCAR, workflow="custom", workflow_spec=workflow)
    assert response.status_code == 400
    assert not response.context.get("submission_spec")


@pytest.mark.parametrize(
    "stages",
    [
        [StageSpec(StageType.RELAX, Theory.HSE06), StageSpec(StageType.PHONON_FORCES, Theory.HSE06)],
        [StageSpec(StageType.RELAX, Theory.HSE06), StageSpec(StageType.PHONON_FORCES, Theory.PBESOL)],
        [StageSpec(StageType.PHONON_FORCES, Theory.PBESOL)],
        [StageSpec(StageType.STATIC, Theory.PBESOL), StageSpec(StageType.PHONON_FORCES, Theory.PBESOL)],
        [StageSpec(StageType.RELAX, Theory.PBESOL, {Modifier.IONS_ONLY}), StageSpec(StageType.PHONON_FORCES, Theory.PBESOL)],
        [*PHONONS.stages, StageSpec(StageType.STATIC, Theory.PBESOL)],
    ],
    ids=["hse06_phonons", "hse06_relax", "no_relax", "after_static", "ions_only_relax", "not_final"],
)
def test_unsupported_phonon_workflow_shapes_are_rejected(stages):
    with pytest.raises(CalculationValidationError):
        validate_workflow_spec(WorkflowSpec(stages))


# --- 7. browser and machine API ---------------------------------------------------------


def test_browser_and_planner_build_the_same_phonon_submission():
    browser = browser_build(SI_POSCAR)
    assert browser.status_code == 200
    ui = browser.context
    api = plan(desired_output="phonons")
    ui_flow = ui["submission_spec"]["flow_spec"]
    api_flow = api.submission_spec["flow_spec"]
    assert ui_flow["workflow_spec"] == api_flow["workflow_spec"]
    assert ui_flow.get("automatic_treatments") == api_flow.get("automatic_treatments")
    assert ui["generated_inputs"]["incar"] == api.generated_inputs["incar"]
    assert ui["generated_inputs"]["phonon_plans"] == api.generated_inputs["phonon_plans"]
    assert "Phonon Plan (stage 3)" in browser.body.decode()


# --- 8. no regression ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("desired_output", "shape"),
    [
        # BMD standard 3: r2SCAN static (v1.11.0: PBE static).
        ("energy_only", [("static", "r2scan")]),
        # BMD standard 3: PBEsol pre-relax + r2SCAN relax (v1.11.0: PBE two-pass).
        ("relaxed_structure", [("relax", "pbesol"), ("relax", "r2scan")]),
        # r2SCAN spec PR 7: the r2SCAN standard's geometry (v1.11.0: PBE two-pass).
        ("electronic_dos", [("relax", "pbesol"), ("relax", "r2scan"), ("static", "hse06"), ("dos", "hse06")]),
        (
            "electronic_band_structure",
            [("relax", "pbesol"), ("relax", "r2scan"), ("static", "hse06"), ("band_structure", "hse06")],
        ),
    ],
)
def test_existing_desired_outputs_are_unchanged(desired_output, shape):
    workflow = desired_output_workflow_spec(desired_output)
    assert [(stage.stage_type.value, stage.theory.value) for stage in workflow.stages] == shape
    resolved = plan(desired_output=desired_output)
    assert "phonon_plans" not in resolved.generated_inputs
    assert "phonon" not in resolved.generated_inputs["incar"].lower()
