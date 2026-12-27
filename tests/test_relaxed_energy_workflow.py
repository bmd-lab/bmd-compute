"""Relaxed Energy Desired Output (E1).

Relaxed Energy is the BMD r2SCAN standard (BMD standard 3; v1.11.0: two PBE
Geometry Optimisations and a PBE Static Energy): atomate2's MP24 three-job
flow, a PBEsol pre-relaxation, an r2SCAN relaxation and an r2SCAN Static
Energy, run in one allocation. It reuses the existing stage definitions
unchanged: its relaxations are exactly the Relaxed Structure stages and its
static exactly the Energy only static, each stage starts from the previous
stage's final structure, the automatic treatments apply exactly as they do to
the same stages elsewhere, and the energy is read from the final static while
the structure is the one the r2SCAN relax produced.

The legacy ``energy_only`` identifier keeps its single-point meaning for the
machine API, BMD Run and historical records, and is only hidden from the
browser's Desired Output menu.
"""

from __future__ import annotations

import json
import re
import warnings

import pytest
from starlette.requests import Request

import main
import test_automatic_soc as soc_cases
import test_input_reference_contract as reference_cases
import test_results as results_cases
from backend.calculations import r2scan_standard
from backend.calculations.models import Modifier, StageSpec, StageType, Theory, WorkflowSpec
from backend.calculations.registry import (
    BROWSER_HIDDEN_DESIRED_OUTPUTS,
    calculation_form_options,
    desired_output_from_workflow_spec,
    desired_output_label,
    desired_output_workflow_spec,
    workflow_result_stage_directory,
    workflow_stage_directories,
)
from backend.calculations.resources import walltime_seconds
from backend.generated_inputs import preview_generated_inputs
from backend.parser import parse_structure
from conftest import planned
from backend.results import parse_vasp_result_files, result_stage_directory_from_submission_spec
from backend.workflow_summary import calculation_plan_from_workflow_spec
from backend.workflows import build_atomate2_flow_for_workflow_spec
from compute_api import plan_digest as plan_digest_module
from compute_api.plan_digest import compute_plan_digest
from compute_api.projection import plan_stage_previews


SI_POSCAR = reference_cases.SI_POSCAR
# Rocksalt NiO (a = 4.17 A, primitive cell). The shared reference_cases NiO is a
# CsCl-type toy cell with 3.7 A Ni-O contacts, which CrystalNN reads as
# zero-dimensional (a molecular solid) and so now also receives D3; these
# tests are about DFT+U and spin on a real oxide.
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
BI2SE3_POSCAR = soc_cases.BI2SE3_POSCAR
FE_POSCAR = """Fe
2.87
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Fe
1
direct
0.0 0.0 0.0
"""

PRE_EXISTING_DESIRED_OUTPUTS = (
    "energy_only",
    "relaxed_structure",
    "electronic_dos",
    "electronic_band_structure",
    "phonons",
)


def _pairs(workflow: WorkflowSpec) -> list[tuple[str, str]]:
    return [(stage.stage_type.value, stage.theory.value) for stage in workflow.stages]


def _plan(structure=SI_POSCAR, desired_output="relaxed_energy", custom=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return main.plan_calculation_request(
            structure_text=structure,
            fmt="poscar",
            desired_output=None if custom is not None else desired_output,
            custom_workflow=custom,
            timestamp="20260101-120000",
            submission_attempt_id="7f0c2a52-3d61-4c1e-9a55-0e1e5c3a7b11",
        )


def _stage_material(plan):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        material = plan_digest_module.stage_input_material(plan_stage_previews(plan))
    return [{key: value for key, value in stage.items() if key != "index"} for stage in material]


def _resolved_modifiers(plan):
    return [sorted(modifier.value for modifier in stage.modifiers) for stage in plan.workflow_spec.stages]


def _build(structure=SI_POSCAR, *, workflow, workflow_spec_json=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        response = main.build_workflow(
            Request({"type": "http", "method": "POST", "path": "/build-workflow", "headers": []}),
            structure=structure,
            fmt="poscar",
            purpose=None,
            theory=None,
            modifiers=None,
            cpus=None,
            memory_gb=None,
            walltime=None,
            queue=None,
            workflow_spec_json=workflow_spec_json,
            workflow=workflow,
            method=None,
        )
    assert response.status_code == 200, response.context.get("calculation_error")
    return response


def _select_block(html: str) -> str:
    start = html.index('id="desired-output-select"')
    return html[start:html.index("</select>", start)]


# ------------------------------------------------- 1. composition and order


def test_relaxed_energy_is_the_mp24_pbesol_relax_r2scan_relax_then_r2scan_static():
    workflow = desired_output_workflow_spec("relaxed_energy")

    # BMD standard 3: the MP24 jobs (v1.11.0: [relax pbe, relax pbe, static pbe]).
    assert _pairs(workflow) == [("relax", "pbesol"), ("relax", "r2scan"), ("static", "r2scan")]
    # Each stage is marked as its MP24 job (v1.11.0: geometry_relaxation on the relaxes).
    assert [stage.options for stage in workflow.stages] == [
        r2scan_standard.job_option(r2scan_standard.PRE_RELAX),
        r2scan_standard.job_option(r2scan_standard.RELAX),
        r2scan_standard.job_option(r2scan_standard.STATIC),
    ]
    assert workflow.recipe == "relaxed_energy"
    assert all(not stage.modifiers for stage in workflow.stages)
    assert desired_output_from_workflow_spec(workflow) == "relaxed_energy"
    # BMD standard 3: labels name the functional (v1.11.0: unqualified PBE labels).
    assert calculation_plan_from_workflow_spec(workflow) == [
        "Geometry Optimisation (PBEsol)",
        "Geometry Optimisation (r2SCAN)",
        "Static Energy (r2SCAN)",
    ]
    assert workflow_stage_directories(workflow) == ("stage_01", "stage_02", "stage_03")


def test_relaxed_energy_is_the_first_browser_option_with_its_label_and_description():
    options = calculation_form_options()["desired_outputs"]
    first = options[0]

    assert first["value"] == "relaxed_energy"
    assert first["label"] == "Relaxed Energy"
    assert first["description"] == "Optimises the crystal structure and calculates its final total energy."
    assert first["workflow_spec"] == desired_output_workflow_spec("relaxed_energy").to_dict()
    assert desired_output_label("relaxed_energy") == "Relaxed Energy"


# --------------------------------------------- 2. structure chaining (flow graph)


def _flow(desired_output):
    structure = parse_structure(SI_POSCAR, "poscar")
    flow = build_atomate2_flow_for_workflow_spec(
        structure,
        planned(structure, desired_output_workflow_spec(desired_output)),
        label="Si",
        resources={"ntasks": 24},
    )
    return structure, flow


def test_each_stage_starts_from_the_previous_stage_final_structure():
    structure, flow = _flow("relaxed_energy")
    # BMD standard 3: the three MP24 jobs and no geometry_convergence
    # controller (v1.11.0: stage_01, stage_02, geometry_convergence, stage_03).
    first_relax, second_relax, static = flow.jobs

    assert [job.name for job in flow.jobs] == ["stage_01", "stage_02", "stage_03"]
    assert flow.metadata["bmd_stage_directories"] == ("stage_01", "stage_02", "stage_03")
    assert first_relax.function_args == (structure,)

    second_input = second_relax.function_args[0]
    assert second_input.uuid == first_relax.uuid
    assert second_input.attributes == (("a", "structure"),)
    # MP24RelaxMaker reads the pre-relaxation's directory, as atomate2's own
    # MP24 flow (v1.11.0: the PBE second pass started from a new basis).
    assert second_relax.function_kwargs["prev_dir"].uuid == first_relax.uuid
    assert second_relax.function_kwargs["prev_dir"].attributes == (("a", "dir_name"),)

    # The final static receives the r2SCAN relax's geometry, never the
    # pre-relaxation's or the input structure (v1.11.0: the controller's
    # accepted geometry).
    static_input = static.function_args[0]
    assert static_input.uuid == second_relax.uuid
    assert static_input.uuid != first_relax.uuid
    assert static_input.attributes == (("a", "structure"),)
    # It also reads that stage's directory (the existing chaining, unchanged).
    prev_dir = static.function_kwargs["prev_dir"]
    assert prev_dir.uuid == second_relax.uuid
    assert prev_dir.attributes == (("a", "dir_name"),)
    # BMD's own artifact plumbing copies nothing (unchanged policy); the copies
    # are atomate2's own MP24 ones, WAVECAR and CHGCAR into jobs 2 and 3
    # (BMD standard 3; v1.11.0: no stage copied charge densities or wavefunctions).
    assert all(
        artifact == {"write_wavecar": False, "copy_from_previous": []}
        for artifact in flow.metadata["bmd_stage_artifacts"]
    )
    assert [job.function.__self__.copy_vasp_kwargs for job in flow.jobs] == [
        {},
        {"additional_vasp_files": ("WAVECAR", "CHGCAR")},
        {"additional_vasp_files": ("WAVECAR", "CHGCAR")},
    ]


def test_the_pbe_static_after_a_two_pass_relaxation_starts_from_the_accepted_geometry():
    # Re-pointed from Relaxed Energy (v1.11.0) to Electronic DOS, which still
    # has the PBE two-pass relaxation and its geometry_convergence controller.
    structure, flow = _flow("electronic_dos")
    first_relax, second_relax, controller, static, dos = flow.jobs

    assert [job.name for job in flow.jobs] == ["stage_01", "stage_02", "geometry_convergence", "stage_03", "stage_04"]
    assert flow.metadata["bmd_stage_directories"] == (
        "stage_01",
        "stage_02",
        "geometry_convergence",
        "stage_03",
        "stage_04",
    )
    assert first_relax.function_args == (structure,)
    second_input = second_relax.function_args[0]
    assert second_input.uuid == first_relax.uuid
    assert second_input.attributes == (("a", "structure"),)

    # The adaptive geometry convergence follows the SECOND relax; the static
    # receives the geometry it accepted (the second relax's, or its single
    # refinement's), never the first relax's or the input structure.
    assert controller.function_args[0].uuid == second_relax.uuid
    static_input = static.function_args[0]
    assert static_input.uuid == controller.uuid
    assert static_input.uuid != first_relax.uuid
    assert static_input.attributes == (("a", "structure"),)
    prev_dir = static.function_kwargs["prev_dir"]
    assert prev_dir.uuid == controller.uuid  # the accepted relaxation's directory
    assert prev_dir.attributes == (("a", "dir_name"),)
    assert dos.function_args[0].uuid == static.uuid
    # No stage copies charge densities or wavefunctions (unchanged policy).
    assert all(
        artifact == {"write_wavecar": False, "copy_from_previous": []}
        for artifact in flow.metadata["bmd_stage_artifacts"]
    )


# --------------------------------------------------------- 3. treatments


def test_plain_pbe_structure_receives_only_always_on_spin():
    # Method considerations policy v8: every structure is spin-polarised.
    plan = _plan(SI_POSCAR)
    assert _resolved_modifiers(plan) == [["spin_polarized"]] * 3


def test_dft_u_and_spin_apply_to_every_stage():
    # No U (method considerations policy 9, r2SCAN spec PR 4): the three jobs
    # are the r2SCAN standard, which has no +U; spin is still on every stage.
    plan = _plan(NIO_POSCAR)
    assert _resolved_modifiers(plan) == [["spin_polarized"]] * 3


def test_spin_applies_to_every_stage_for_a_magnetic_metal():
    plan = _plan(FE_POSCAR)
    assert all("spin_polarized" in modifiers for modifiers in _resolved_modifiers(plan))


def test_d3_on_every_stage_and_soc_only_on_the_final_static():
    plan = _plan(BI2SE3_POSCAR)

    # Always-on spin on every stage, the SOC static included (policy v8).
    # Policy 9 / decision C: D3 is applied only to PBE relax/static stages, so
    # none of the r2SCAN standard's (v1.11.0: dispersion on all three stages).
    assert _resolved_modifiers(plan) == [
        ["spin_polarized"],
        ["spin_polarized"],
        ["soc", "spin_polarized"],
    ]
    executables = [item["executable"] for item in plan.generated_inputs["vasp_executables"]]
    assert executables == ["vasp_std", "vasp_std", "vasp_ncl"]

    # D3 on every PBE relaxation: re-pointed to Electronic DOS's two-pass PBE
    # relaxation (v1.11.0: Relaxed Energy's). The HSE06 stages never had D3
    # and never take SOC here.
    dos_plan = _plan(BI2SE3_POSCAR, "electronic_dos")
    assert _resolved_modifiers(dos_plan) == [
        ["dispersion", "spin_polarized"],
        ["dispersion", "spin_polarized"],
        ["spin_polarized"],
        ["spin_polarized"],
    ]


@pytest.mark.parametrize("structure", [SI_POSCAR, NIO_POSCAR, BI2SE3_POSCAR, FE_POSCAR])
def test_stages_reuse_existing_definitions_with_no_new_incar_defaults(structure):
    # Relaxes 1-2 are exactly the Relaxed Structure stages and stage 3 is
    # exactly the Energy only static, input for input (INCAR, KPOINTS, POSCAR,
    # POTCAR symbols, executable) and treatment for treatment.
    relaxed_energy = _stage_material(_plan(structure, "relaxed_energy"))
    relaxed_structure = _stage_material(_plan(structure, "relaxed_structure"))
    energy_only = _stage_material(_plan(structure, "energy_only"))

    assert relaxed_energy[:2] == relaxed_structure
    # BMD standard 3: the static is the Energy only static exactly, ENCUT
    # included (MP24's 680 eV, no cutoff record and no geometry_convergence
    # floor; v1.11.0: ENCUT = max(Energy only's, the controller's refinement_encut)).
    assert relaxed_energy[2:] == energy_only
    assert [stage["incar"]["ENCUT"] for stage in relaxed_energy] == [r2scan_standard.ENCUT_EV] * 3
    # KSPACING, not a KPOINTS file (v1.11.0: an explicit KPOINTS mesh); the
    # preview shows 0.22, the first job's value, the later jobs' being set at
    # run time from the previous job's band gap.
    assert [stage["kpoints_text"] for stage in relaxed_energy] == [None] * 3
    assert [stage["incar"]["KSPACING"] for stage in relaxed_energy] == [r2scan_standard.KSPACING_UNKNOWN_GAP] * 3
    assert all(
        "geometry_convergence" not in stage.options and "plane_wave_cutoff" not in stage.options
        for stage in _plan(structure, "relaxed_energy").workflow_spec.stages
    )
    assert _resolved_modifiers(_plan(structure, "relaxed_energy")) == (
        _resolved_modifiers(_plan(structure, "relaxed_structure"))
        + _resolved_modifiers(_plan(structure, "energy_only"))
    )


# ------------------------------------------------- 4. generated-input preview


def test_generated_inputs_preview_all_three_stages():
    structure = parse_structure(SI_POSCAR, "poscar")
    preview = preview_generated_inputs(
        structure,
        planned(structure, desired_output_workflow_spec("relaxed_energy")),
        resources={"ntasks": 24},
    )
    headers = [line for line in preview["incar"].splitlines() if line.startswith("# Stage")]

    # BMD standard 3: the MP24 jobs (v1.11.0: three PBE stage headers).
    assert headers == [
        "# Stage 1 - Geometry Optimisation (PBEsol)",
        "# Stage 2 - Geometry Optimisation (r2SCAN)",
        "# Stage 3 - Static Energy (r2SCAN)",
    ]
    stage_texts = preview["incar"].split("# Stage ")[1:]
    assert "IBRION = 2" in stage_texts[0] and "ISIF = 3" in stage_texts[0]
    assert "IBRION = 2" in stage_texts[1] and "ISIF = 3" in stage_texts[1]
    # MP24 relaxes: PBEsol, then r2SCAN, Gaussian smearing (BMD standard 3).
    assert "GGA = Ps" in stage_texts[0] and "ISMEAR = 0" in stage_texts[0]
    assert "METAGGA = R2scan" in stage_texts[1] and "ISMEAR = 0" in stage_texts[1]
    assert "NSW = 0" in stage_texts[2]
    assert "ISMEAR = -5" in stage_texts[2]
    assert "METAGGA = R2scan" in stage_texts[2]
    assert [item["stage"] for item in preview["vasp_executables"]] == [1, 2, 3]


def test_build_page_previews_all_three_stages():
    response = _build(workflow="relaxed_energy")
    context = response.context

    assert context["selected_workflow"]["desired_output"] == "relaxed_energy"
    assert [stage["stage_type"] for stage in context["selected_workflow"]["stages"]] == [
        "relax",
        "relax",
        "static",
    ]
    assert context["generated_inputs"]["incar"].count("# Stage ") == 3
    # BMD standard 3: labels name the functional (v1.11.0: unqualified PBE labels).
    assert context["calculation"]["calculation_plan"] == [
        "Geometry Optimisation (PBEsol)",
        "Geometry Optimisation (r2SCAN)",
        "Static Energy (r2SCAN)",
    ]


# ------------------------------------------ 5. final energy and structure


def test_results_are_read_from_the_final_static_stage():
    plan = _plan(SI_POSCAR)

    assert workflow_result_stage_directory(plan.workflow_spec) == "stage_03"
    assert result_stage_directory_from_submission_spec(plan.submission_spec) == "stage_03"


def test_final_energy_comes_from_the_static_and_no_ionic_convergence_is_claimed():
    # The parser reads the final stage's vasprun: its final energy is the
    # static energy and its final structure is the (unchanged, NSW = 0)
    # structure the second relax produced.
    files = {
        "contcar": {"path": "/remote/stage_03/CONTCAR", "text": "contcar"},
        "outcar": {"path": "/remote/stage_03/OUTCAR", "text": "outcar"},
        "vasprun": {"path": "/remote/stage_03/vasprun.xml", "text": "<modeling />"},
    }
    context = {
        **results_cases.monitoring_success,
        "workflow_spec": desired_output_workflow_spec("relaxed_energy").to_dict(),
    }
    with results_cases.fake_pymatgen_results_modules():
        result = parse_vasp_result_files(files, context)

    assert result["status"] == "success"
    assert result["final_energy_ev"] == -4.0
    assert result["final_formula"] == "Si"
    assert result["electronic_convergence"] is True
    # A static final stage reports no ionic convergence (its relaxes must
    # have finished successfully for the static to run at all).
    assert result["ionic_convergence"] is None
    assert result["converged_ionic"] is None


def test_remote_and_local_result_parsers_agree_for_relaxed_energy(tmp_path):
    context = {
        **results_cases.monitoring_success,
        "workflow_spec": desired_output_workflow_spec("relaxed_energy").to_dict(),
    }
    results_cases.assert_remote_parser_matches_local_parser(
        tmp_path, context, ("contcar", "outcar", "vasprun")
    )


# -------------------------------------------------------------- 6. resources


def test_one_allocation_sized_for_all_three_stages():
    relaxed_energy = _plan(BI2SE3_POSCAR, "relaxed_energy")
    relaxed_structure = _plan(BI2SE3_POSCAR, "relaxed_structure")
    energy_only = _plan(BI2SE3_POSCAR, "energy_only")

    estimate = relaxed_energy.submission_spec["flow_spec"]["resource_selection"]["walltime_estimate"]
    workflow_stages = [stage for stage in estimate["stages"] if not stage.get("geometry_convergence_role")]
    assert [stage["stage_type"] for stage in workflow_stages] == ["relax", "relax", "static"]
    # BMD standard 3: no adaptive geometry convergence, so no worst-case
    # controller stages (v1.11.0: plus initial_probe, refinement, final_probe).
    assert estimate["stages"] == workflow_stages

    # One SLURM allocation, single node, for the whole workflow.
    assert relaxed_energy.submission_spec["resources"]["nodes"] == 1
    assert len(relaxed_energy.submission_spec["flow_spec"]["workflow_spec"]["stages"]) == 3

    hours = {
        name: walltime_seconds(plan.execution_resources.walltime)
        for name, plan in {
            "relaxed_energy": relaxed_energy,
            "relaxed_structure": relaxed_structure,
            "energy_only": energy_only,
        }.items()
    }
    assert hours["relaxed_energy"] > hours["relaxed_structure"]
    assert hours["relaxed_energy"] > hours["energy_only"]


def test_per_stage_estimates_match_the_component_workflows():
    def stage_seconds(plan):
        estimate = plan.submission_spec["flow_spec"]["resource_selection"]["walltime_estimate"]
        return [stage["seconds"] for stage in estimate["stages"] if not stage.get("geometry_convergence_role")]

    def convergence_seconds(plan):
        estimate = plan.submission_spec["flow_spec"]["resource_selection"]["walltime_estimate"]
        return [stage["seconds"] for stage in estimate["stages"] if stage.get("geometry_convergence_role")]

    relaxed_energy = stage_seconds(_plan(SI_POSCAR, "relaxed_energy"))
    assert relaxed_energy[:2] == stage_seconds(_plan(SI_POSCAR, "relaxed_structure"))
    # The static's floor (the highest possible relaxation cutoff) can make it
    # costlier than the Energy only static, never cheaper.
    assert relaxed_energy[2] >= stage_seconds(_plan(SI_POSCAR, "energy_only"))[0]
    assert convergence_seconds(_plan(SI_POSCAR, "relaxed_energy")) == convergence_seconds(_plan(SI_POSCAR, "relaxed_structure"))


# ------------------------------------------------- 7. browser / API parity


def test_browser_build_and_api_plan_resolve_the_same_relaxed_energy_digest():
    response = _build(BI2SE3_POSCAR, workflow="relaxed_energy")
    ui = response.context
    api_plan = _plan(BI2SE3_POSCAR)
    structure_obj = parse_structure(BI2SE3_POSCAR, "poscar")
    ui_plan = main.CalculationPlan(
        structure=structure_obj,
        workflow_spec=main.WorkflowSpec.from_dict(ui["submission_spec"]["flow_spec"]["workflow_spec"]),
        default_treatment_resolution=ui["default_treatment_resolution"],
        method_considerations=ui["method_considerations"],
        execution_resources=ui["selected_resources"],
        summary=ui["summary"],
        generated_inputs=ui["generated_inputs"],
        submission_spec=ui["submission_spec"],
    )

    assert ui_plan.workflow_spec.to_dict() == api_plan.workflow_spec.to_dict()
    assert _stage_material(ui_plan) == _stage_material(api_plan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ui_digest = compute_plan_digest(
            structure=structure_obj,
            submission_spec=ui["submission_spec"],
            stage_previews=plan_stage_previews(ui_plan),
        )
        api_digest = compute_plan_digest(
            structure=api_plan.structure,
            submission_spec=api_plan.submission_spec,
            stage_previews=plan_stage_previews(api_plan),
        )
    assert ui_digest == api_digest


# ------------------------------------------- 8. historical energy_only unchanged


def test_energy_only_keeps_its_single_point_meaning():
    workflow = desired_output_workflow_spec("energy_only")

    # BMD standard 3: the r2SCAN static (v1.11.0: a PBE static).
    assert _pairs(workflow) == [("static", "r2scan")]
    assert workflow.recipe == "energy_only"
    assert desired_output_label("energy_only") == "Energy only"
    assert "energy_only" in BROWSER_HIDDEN_DESIRED_OUTPUTS
    assert "energy_only" not in {option["value"] for option in calculation_form_options()["desired_outputs"]}

    plan = _plan(SI_POSCAR, "energy_only")
    assert _pairs(plan.workflow_spec) == [("static", "r2scan")]
    # A single-stage run is still read from the run directory itself.
    assert result_stage_directory_from_submission_spec(plan.submission_spec) is None
    assert len(_stage_material(plan)) == 1
    assert plan.submission_spec["label"] == "vasp_run_static"


def test_custom_single_static_is_unchanged_and_stays_custom_in_the_browser():
    # A Custom static keeps exactly what the student selects; with Spin
    # Polarised selected it is the same science as the legacy single point,
    # which receives always-on spin (method considerations policy v8).
    # BMD standard 3 / decision D1: the legacy single point is the r2SCAN
    # static, and a Custom r2SCAN static builds the same MP24StaticMaker
    # (v1.11.0: a Custom PBE static, now refused without a PBE analysis).
    custom = {
        "stages": [
            {"stage_type": "static", "theory": "r2scan", "modifiers": ["spin_polarized"], "options": {}}
        ]
    }
    custom_plan = _plan(SI_POSCAR, custom=custom)
    legacy_plan = _plan(SI_POSCAR, "energy_only")

    assert _stage_material(custom_plan) == _stage_material(legacy_plan)
    # A Custom single static is not relabelled as the hidden legacy output.
    context = main.page_context(
        selected_workflow=WorkflowSpec([StageSpec(StageType.STATIC, Theory.R2SCAN)], recipe=None)
    )
    assert context["selected_workflow"]["desired_output"] == "custom"
    assert context["selected_workflow"]["hidden_desired_output_label"] is None


def test_legacy_energy_only_form_post_builds_and_displays_energy_only():
    # BMD Run's v1 browser path and historical forms post workflow=energy_only.
    response = _build(SI_POSCAR, workflow="energy_only")
    html = response.template.render(response.context)
    select_block = _select_block(html)

    assert response.context["selected_workflow"]["desired_output"] == "energy_only"
    assert [stage["stage_type"] for stage in response.context["selected_workflow"]["stages"]] == ["static"]
    # The selector shows the legacy output as the selected option, never a
    # different Desired Output than the one that was built.
    assert re.search(r'<option value="energy_only" selected data-workflow-spec="[^"]*">\s*Energy only \(legacy\)\s*</option>', select_block)
    assert select_block.count("selected") == 1
    # Choosing the legacy option again in the browser restores its own managed
    # single-point workflow, which it carries on the option.
    assert json.loads(response.context["selected_workflow"]["hidden_desired_output_workflow_spec"]) == (
        desired_output_workflow_spec("energy_only").to_dict()
    )
    # Prepare and Submit carry the legacy identifier unchanged.
    assert html.count('<input type="hidden" name="workflow" value="energy_only">') == 2


# ----------------------------------------------- 9. BMD Run compatibility


def test_machine_api_still_accepts_every_pre_existing_identifier():
    for desired_output in PRE_EXISTING_DESIRED_OUTPUTS:
        assert desired_output_workflow_spec(desired_output) is not None, desired_output
    plan = _plan(SI_POSCAR, "energy_only")
    assert plan.submission_spec["status"]


def test_relaxed_energy_is_the_only_new_identifier():
    from backend.calculations.registry import _desired_output_workflows

    identifiers = {value for value, _, _, _ in _desired_output_workflows()}
    # ``phase_diagram_static`` is the Phase diagram feature's own hidden recipe
    # (backend.calculations.phase_diagram_recipe), not offered in the menu.
    assert identifiers - set(PRE_EXISTING_DESIRED_OUTPUTS) == {"relaxed_energy", "custom", "phase_diagram_static"}


# ------------------------------------------ 10. existing workflows unchanged


def test_existing_desired_outputs_keep_their_stages():
    # Relaxed Structure is the r2SCAN standard's two relaxations (BMD
    # standard 3; v1.11.0: the PBE two-pass relaxation); the PBE analyses
    # keep the two-pass BMD Standard Geometry Relaxation.
    assert _pairs(desired_output_workflow_spec("relaxed_structure")) == [("relax", "pbesol"), ("relax", "r2scan")]
    assert _pairs(desired_output_workflow_spec("electronic_dos")) == [
        ("relax", "pbe"),
        ("relax", "pbe"),
        ("static", "hse06"),
        ("dos", "hse06"),
    ]
    assert _pairs(desired_output_workflow_spec("electronic_band_structure")) == [
        ("relax", "pbe"),
        ("relax", "pbe"),
        ("static", "hse06"),
        ("band_structure", "hse06"),
    ]
    assert _pairs(desired_output_workflow_spec("phonons")) == [
        ("relax", "pbe"),
        ("relax", "pbe"),
        ("phonon_forces", "pbe"),
    ]
    for name in PRE_EXISTING_DESIRED_OUTPUTS:
        assert desired_output_from_workflow_spec(desired_output_workflow_spec(name)) == name


@pytest.mark.parametrize(
    ("stages", "expected"),
    [
        # Decision D1: the r2SCAN standard's own shapes (v1.11.0: the same
        # shapes in PBE, now refused without a PBE analysis).
        ([("relax", "pbesol"), ("relax", "r2scan"), ("static", "r2scan")], "custom"),
        ([("static", "r2scan")], "custom"),
        # No Custom workflow is relabelled from its stage shape (see
        # test_custom_workflow_identity.py for every shape).
        ([("relax", "pbesol"), ("relax", "r2scan")], "custom"),
    ],
)
def test_custom_workflows_are_not_relabelled_as_relaxed_energy_or_energy_only(stages, expected):
    # The browser sends a Custom workflow with no recipe. A Custom
    # relax -> relax -> static must stay Custom after Build so that Prepare and
    # Submit carry workflow=custom, not a managed Desired Output that would be
    # re-resolved with automatic treatments.
    custom = {
        "stages": [
            {"stage_type": stage, "theory": theory, "modifiers": [], "options": {}}
            for stage, theory in stages
        ],
        "label": None,
        "recipe": None,
    }
    response = _build(
        BI2SE3_POSCAR,
        workflow="custom",
        workflow_spec_json=json.dumps(custom),
    )
    selected = response.context["selected_workflow"]

    assert selected["desired_output"] == expected
    assert selected["hidden_desired_output_label"] is None
    # Custom workflows receive no automatic treatments.
    assert all(stage["modifiers"] == [] for stage in selected["stages"])
