"""The BMD r2SCAN standard: atomate2's MP24 workflow, unmodified (r2SCAN spec 2.3).

The standard's three jobs are built from atomate2's own makers and input sets.
BMD changes only the job name, the stop rule, Custodian's handlers
(``FrozenJobErrorHandler`` excluded), ``NCORE`` and its spin/SOC treatment.
These tests compare every generated INCAR value with atomate2's untouched
maker, so any other difference fails.
"""

from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

import main
from backend.calculations import r2scan_standard
from backend.calculations.geometry_relaxation import (
    POTCAR_RECORD_OPTION_KEY,
    PROTOCOL_OPTION_KEY,
    V111_CUTOFF_OPTION_KEY,
    protocol_option,
)
from backend.calculations.models import Modifier, StageSpec, StageType, Theory, WorkflowSpec
from backend.calculations.registry import (
    CUSTOM_PBE_PRECURSOR_CODE,
    CalculationValidationError,
    desired_output_workflow_spec,
    validate_user_workflow_spec,
    validate_workflow_spec,
)
from backend.calculations.resources import ALLOWED_CPU_COUNTS, DEFAULT_NCORE
from backend.workflows import build_atomate2_flow_for_workflow_spec

SI = Structure(Lattice.cubic(5.43), ["Si"] * 2, [[0, 0, 0], [0.25, 0.25, 0.25]])
AU = Structure(Lattice.cubic(4.08), ["Au"] * 4, [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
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
RESOURCES = {"nodes": 1, "ntasks_per_node": 48}
SPIN = frozenset({Modifier.SPIN_POLARIZED})


def _flow(stages, structure=SI):
    return build_atomate2_flow_for_workflow_spec(structure, WorkflowSpec(stages, recipe="test"), resources=RESOURCES)


def _atomate2_reference_incar(job: str, structure=SI) -> dict:
    from atomate2.vasp.jobs.mp import MP24PreRelaxMaker, MP24RelaxMaker, MP24StaticMaker

    maker = {"pre_relax": MP24PreRelaxMaker, "relax": MP24RelaxMaker, "static": MP24StaticMaker}[job]()
    return dict(maker.input_set_generator.get_input_set(structure, potcar_spec=True).incar)


@pytest.mark.parametrize("job", r2scan_standard.JOBS)
def test_each_job_is_atomate2s_own_maker_with_only_bmds_allowed_changes(job):
    flow = _flow(r2scan_standard.standard_stages(SPIN))
    built = flow.jobs[r2scan_standard.JOBS.index(job)]
    assert type(built.maker).__name__ == r2scan_standard.ATOMATE2_MAKERS[job].rsplit(".", 1)[1]
    incar = dict(built.maker.input_set_generator.get_input_set(SI, potcar_spec=True).incar)
    reference = _atomate2_reference_incar(job)
    # The only added key is NCORE; ISPIN is MP24's own value (2) under BMD's spin rule.
    assert set(incar) - set(reference) == {"NCORE"}
    assert set(reference) - set(incar) == set()
    assert {key: value for key, value in incar.items() if key != "NCORE"} == reference
    assert reference["ENCUT"] == r2scan_standard.ENCUT_EV and reference["LMAXMIX"] == 6


def test_the_jobs_run_in_atomate2s_order_and_copy_atomate2s_files():
    flow = _flow(r2scan_standard.standard_stages(SPIN))
    makers = [job.maker for job in flow.jobs]
    assert [maker.input_set_generator.xc_functional for maker in makers] == ["PBEsol", "r2SCAN", "r2SCAN"]
    assert makers[0].copy_vasp_kwargs == {}
    assert makers[1].copy_vasp_kwargs == {"additional_vasp_files": ("WAVECAR", "CHGCAR")}
    assert makers[2].copy_vasp_kwargs == {"additional_vasp_files": ("WAVECAR", "CHGCAR")}
    # Jobs 2 and 3 read the previous job's directory, which is where auto_kspacing reads the gap.
    assert flow.jobs[1].function_kwargs["prev_dir"].uuid == flow.jobs[0].uuid
    assert flow.jobs[2].function_kwargs["prev_dir"].uuid == flow.jobs[1].uuid


def test_custodian_runs_atomate2s_defaults_without_the_frozen_job_handler():
    from atomate2.vasp.run import DEFAULT_HANDLERS

    flow = _flow(r2scan_standard.standard_stages(SPIN))
    expected = [type(handler).__name__ for handler in DEFAULT_HANDLERS if type(handler).__name__ != "FrozenJobErrorHandler"]
    for job in flow.jobs:
        names = [type(handler).__name__ for handler in job.maker.run_vasp_kwargs["handlers"]]
        assert names == expected
        assert {"LargeSigmaHandler", "KspacingMetalHandler", "IncorrectSmearingHandler"} <= set(names)
        # VaspErrorHandler is atomate2's own, with no BMD error exclusions: the
        # tetrahedron errors (tet, dentet; spec Q-D2, Q-D4) are handled as atomate2 handles them.
        from custodian.vasp.handlers import VaspErrorHandler

        default = next(handler for handler in DEFAULT_HANDLERS if isinstance(handler, VaspErrorHandler))
        used = next(handler for handler in job.maker.run_vasp_kwargs["handlers"] if isinstance(handler, VaspErrorHandler))
        assert used.as_dict() == default.as_dict()
        assert {"tet", "dentet"} <= set(used.errors_subset_to_catch)


@pytest.mark.parametrize("cpus", ALLOWED_CPU_COUNTS)
def test_kpar_times_ncore_divides_every_allowed_cpu_count_on_every_standard_job(cpus):
    """VASP needs the ranks divisible by KPAR x NCORE, or it changes them or stops.

    NCORE is BMD's DEFAULT_NCORE (4) on every job; KPAR is MP24's own (1 in the
    static, unset in the relaxations, VASP's default 1); the planner accepts only
    ALLOWED_CPU_COUNTS. Checked on the generated INCAR of every r2SCAN standard
    job the planner sizes, SOC static included.
    """

    import warnings

    from pymatgen.io.vasp import Poscar

    from compute_api.projection import plan_stage_previews

    for structure, desired_output in ((SI_POSCAR, "energy_only"), (SI_POSCAR, "relaxed_structure"),
                                      (SI_POSCAR, "relaxed_energy"), (Poscar(AU).get_str(), "energy_only")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plan = main.plan_calculation_request(
                structure_text=structure, fmt="poscar", desired_output=desired_output, resources={"cpus": cpus}
            )
            previews = plan_stage_previews(plan)
        assert plan.execution_resources.cpus == cpus
        assert len(previews) == len(plan.workflow_spec.stages) > 0
        for stage, preview in zip(plan.workflow_spec.stages, previews):
            assert r2scan_standard.stage_job(stage) is not None, desired_output
            incar = dict(preview["input_set"].incar)
            assert "NPAR" not in incar
            assert int(incar["NCORE"]) == DEFAULT_NCORE
            assert cpus % (int(incar.get("KPAR", 1)) * int(incar["NCORE"])) == 0, (desired_output, incar.get("KPAR"))


def test_a_soc_static_keeps_mp24s_settings_and_adds_bmds_soc_treatment():
    stages = [
        *r2scan_standard.relaxation_stages(SPIN),
        StageSpec(StageType.STATIC, Theory.R2SCAN, frozenset({Modifier.SOC}), options=r2scan_standard.job_option("static")),
    ]
    static = _flow(stages, AU).jobs[2].maker
    user = static.input_set_generator.user_incar_settings
    assert user["LSORBIT"] is True and user["LNONCOLLINEAR"] is True and user["GGA_COMPAT"] is False
    assert user["KPAR"] == 1 and "LMAXMIX" not in user
    assert static.run_vasp_kwargs["vasp_cmd"].endswith("vasp_ncl")


def test_a_soc_static_copies_chgcar_but_not_the_collinear_wavecar():
    # V0 S2 Au (job 24743064): a WAVECAR from the collinear r2SCAN relaxation
    # made vasp_ncl fail ("coef"), Custodian deleted it and VASP restarted.
    stages = [
        *r2scan_standard.relaxation_stages(SPIN),
        StageSpec(StageType.STATIC, Theory.R2SCAN, SPIN | {Modifier.SOC}, options=r2scan_standard.job_option("static")),
    ]
    flow = _flow(stages, AU)
    assert flow.jobs[1].maker.copy_vasp_kwargs == {"additional_vasp_files": ("WAVECAR", "CHGCAR")}
    assert flow.jobs[2].maker.copy_vasp_kwargs == {"additional_vasp_files": ("CHGCAR",)}
    assert r2scan_standard.stage_payload(stages[2])["copies_from_previous"] == ["CHGCAR"]
    assert r2scan_standard.stage_payload(stages[1])["copies_from_previous"] == ["WAVECAR", "CHGCAR"]


def test_the_plan_record_carries_no_bmd_cutoff_record_on_the_standards_stages():
    plan = main.plan_calculation_request(structure_text=SI_POSCAR, fmt="poscar", desired_output="relaxed_energy")
    stages = plan.submission_spec["flow_spec"]["workflow_spec"]["stages"]
    assert [(stage["theory"], stage["options"][r2scan_standard.OPTION_KEY]["job"]) for stage in stages] == [
        ("pbesol", "pre_relax"), ("r2scan", "relax"), ("r2scan", "static"),
    ]
    for stage in stages:
        assert set(stage["options"]) == {r2scan_standard.OPTION_KEY}


def test_the_pbesol_phonon_exception_still_gets_bmds_potcar_record():
    # History: up to v1.11.0 (feb3628) this was
    # test_the_pbe_phonon_exception_still_gets_bmds_cutoff_record (plane_wave_cutoff key);
    # v2.0.0 ran it in PBE (spec section 13: PBEsol).
    plan = main.plan_calculation_request(structure_text=SI_POSCAR, fmt="poscar", desired_output="phonons")
    stages = plan.submission_spec["flow_spec"]["workflow_spec"]["stages"]
    assert [stage["theory"] for stage in stages] == ["pbesol", "pbesol", "pbesol"]
    assert all(POTCAR_RECORD_OPTION_KEY in stage["options"] for stage in stages)
    assert not any(r2scan_standard.OPTION_KEY in stage["options"] for stage in stages)


@pytest.mark.parametrize(
    "option",
    [protocol_option(1), {POTCAR_RECORD_OPTION_KEY: {"potcars": []}}, {V111_CUTOFF_OPTION_KEY: {"ENCUT": 520}}],
    ids=["geometry_relaxation", "potcar_identity", "plane_wave_cutoff"],
)
def test_bmds_pbe_relaxation_options_are_refused_on_the_standards_stages(option):
    stage = StageSpec(StageType.RELAX, Theory.R2SCAN, SPIN, options={**r2scan_standard.job_option("relax"), **option})
    with pytest.raises(CalculationValidationError) as raised:
        validate_workflow_spec(WorkflowSpec([r2scan_standard.standard_stage("pre_relax", SPIN), stage]))
    assert raised.value.diagnostic["code"] == "geometry_relaxation_option_on_r2scan_standard"


def test_a_marker_on_the_wrong_stage_or_malformed_is_refused():
    wrong = StageSpec(StageType.STATIC, Theory.R2SCAN, SPIN, options=r2scan_standard.job_option("relax"))
    with pytest.raises(CalculationValidationError) as raised:
        validate_workflow_spec(WorkflowSpec([wrong]))
    assert raised.value.diagnostic["code"] == "r2scan_standard_stage_mismatch"
    malformed = StageSpec(
        StageType.RELAX, Theory.R2SCAN, SPIN,
        options={r2scan_standard.OPTION_KEY: {"protocol": r2scan_standard.PROTOCOL_ID, "version": 2, "job": "relax"}},
    )
    with pytest.raises(CalculationValidationError) as raised:
        validate_workflow_spec(WorkflowSpec([malformed]))
    assert raised.value.diagnostic["code"] == "r2scan_standard_option_invalid"


PS = Theory.PBESOL


@pytest.mark.parametrize(
    "stages",
    [
        [StageSpec(StageType.RELAX, PS), StageSpec(StageType.STATIC, PS), StageSpec(StageType.DOS, PS)],
        [StageSpec(StageType.RELAX, PS), StageSpec(StageType.STATIC, PS), StageSpec(StageType.BAND_STRUCTURE, PS)],
        [StageSpec(StageType.RELAX, PS), StageSpec(StageType.PHONON_FORCES, PS)],
        [StageSpec(StageType.RELAX, Theory.R2SCAN), StageSpec(StageType.STATIC, Theory.R2SCAN)],
        # The standard's pre-relaxation, built by hand: marked by its position.
        [StageSpec(StageType.RELAX, PS), StageSpec(StageType.RELAX, Theory.R2SCAN)],
    ],
    ids=["pbesol_dos", "pbesol_band_structure", "pbesol_phonons", "r2scan", "hand_built_pre_relax"],
)
def test_d1_allows_pbesol_stages_only_as_precursors_of_a_pbesol_analysis(stages):
    # v2.0.0 applied D1 to PBE stages; spec section 13.2 moves it to PBEsol.
    validate_user_workflow_spec(WorkflowSpec(stages))


@pytest.mark.parametrize(
    "stages",
    [
        [StageSpec(StageType.RELAX, PS)],
        [StageSpec(StageType.STATIC, PS)],
        [StageSpec(StageType.RELAX, PS), StageSpec(StageType.STATIC, PS)],
        [StageSpec(StageType.RELAX, PS), StageSpec(StageType.RELAX, PS)],
        [StageSpec(StageType.RELAX, PS), StageSpec(StageType.STATIC, Theory.R2SCAN)],
    ],
    ids=["relax", "static", "relax_static", "double_relax", "pbesol_relax_then_r2scan_static"],
)
def test_d1_refuses_a_pbesol_relaxation_or_static_with_no_pbesol_analysis_after_it(stages):
    with pytest.raises(CalculationValidationError) as raised:
        validate_user_workflow_spec(WorkflowSpec(stages))
    assert raised.value.diagnostic["code"] == CUSTOM_PBE_PRECURSOR_CODE
    assert raised.value.diagnostic["decision"] == "D1"


def test_a_custom_pre_relaxation_gets_the_standards_job_identity():
    # Spec section 13.5: a PBEsol relaxation directly before an r2SCAN relaxation is the
    # standard's MP24 pre-relax; any other PBEsol relaxation is never built as one.
    marked = r2scan_standard.mark_custom_pre_relaxations(
        [StageSpec(StageType.RELAX, PS, SPIN), StageSpec(StageType.RELAX, Theory.R2SCAN, SPIN)])
    assert [r2scan_standard.implicit_job(stage) for stage in marked] == ["pre_relax", "relax"]
    unmarked = r2scan_standard.mark_custom_pre_relaxations(
        [StageSpec(StageType.RELAX, PS), StageSpec(StageType.STATIC, PS), StageSpec(StageType.DOS, PS)])
    assert [r2scan_standard.implicit_job(stage) for stage in unmarked] == [None, None, None]
    assert r2scan_standard.implicit_job(StageSpec(StageType.RELAX, PS)) is None


def test_the_standards_marked_relaxation_is_accepted_in_custom():
    # v2.0.0 refused the recipe's marked stages in Custom ("unsupported stage option(s)
    # 'r2scan_standard'"); the client's marker is now dropped and re-derived from position.
    from backend.calculations.registry import canonical_custom_workflow_spec

    workflow = canonical_custom_workflow_spec(desired_output_workflow_spec("relaxed_structure"))
    assert [r2scan_standard.implicit_job(stage) for stage in workflow.stages] == ["pre_relax", "relax"]


# sha256 of canonical_json(stage_input_material(...)) for Si with no overrides, at v2.0.0
# (tag 73614995) and unchanged by the PBEsol base (spec section 13.5: standard plans must not move).
V200_STANDARD_STAGE_INPUTS = {
    "relaxed_energy": "77c8f65412e1a2eff1033b00bfa4f309751db4a2194fd8148d8e0774e104ecb7",
    "relaxed_structure": "8325e1f62bcbefcd6051243e81d342daa97066b4a9daeb243c9ed89079abebd2",
    "energy_only": "6facf5785b887ce071453f65aa873c5a57dedb2eeae18124536dcb0f8f126755",
    "phase_diagram_static": "6facf5785b887ce071453f65aa873c5a57dedb2eeae18124536dcb0f8f126755",
    "electronic_dos": "d61464738908f44c51bcbb52a19c1edca1a97386031a3ba421e23330c958afe8",
    "electronic_band_structure": "b28fcc4b8aeaa6fa60d783870903e391006295ea8bf767c83942de15c308185d",
}


@pytest.mark.parametrize("desired_output", sorted(V200_STANDARD_STAGE_INPUTS))
def test_the_standard_plans_stage_inputs_are_v200s(desired_output):
    import hashlib

    from backend.generated_inputs import generated_input_stage_previews
    from backend.parser import parse_structure
    from compute_api.canonical import canonical_json
    from compute_api.plan_digest import stage_input_material
    from test_input_reference_contract import SI_POSCAR as REFERENCE_SI

    previews = generated_input_stage_previews(
        parse_structure(REFERENCE_SI, "poscar"), desired_output_workflow_spec(desired_output),
        incar=None, kpoints=None, resources=None, potcar_functional="PBE_64")
    digest = hashlib.sha256(canonical_json(stage_input_material(previews)).encode()).hexdigest()
    assert digest == V200_STANDARD_STAGE_INPUTS[desired_output]


@pytest.mark.parametrize(
    ("desired_output", "jobs"),
    [
        ("relaxed_energy", ["pre_relax", "relax", "static"]),
        ("relaxed_structure", ["pre_relax", "relax"]),
        ("energy_only", ["static"]),
    ],
)
def test_the_standard_desired_outputs_are_the_mp24_jobs(desired_output, jobs):
    workflow = desired_output_workflow_spec(desired_output)
    assert [r2scan_standard.stage_job(stage) for stage in workflow.stages] == jobs
    assert all(PROTOCOL_OPTION_KEY not in dict(stage.options or {}) for stage in workflow.stages)


def test_the_preview_and_the_run_use_the_same_inputs():
    from backend.generated_inputs import generated_input_stage_previews

    workflow = WorkflowSpec(r2scan_standard.standard_stages(SPIN), recipe="relaxed_energy")
    previews = generated_input_stage_previews(SI, workflow, incar=None, kpoints=None, resources=RESOURCES, potcar_functional="PBE_64")
    flow = _flow(r2scan_standard.standard_stages(SPIN))
    run_incar = str(flow.jobs[0].maker.input_set_generator.get_input_set(SI, potcar_spec=True).incar)
    assert str(previews[0]["input_set"]["INCAR"]).strip() == run_incar.strip()


def _rendered_dispersion(workflow):
    from test_method_considerations import mos2_structure

    rendered = main.method_considerations_context(mos2_structure(), workflow=workflow)
    return [
        consideration
        for consideration in rendered["considerations"]
        if consideration["id"] in main.R2SCAN_DISPERSION_LIMITATION_CONSIDERATION_IDS
    ]


def test_an_r2scan_only_plan_shows_the_dispersion_limitation_once():
    # Decision C: nothing on an r2SCAN plan can act on the dispersion
    # consideration, so it is the standard's stated limitation (spec 4.4 (ii)).
    cards = _rendered_dispersion(desired_output_workflow_spec("relaxed_energy"))
    assert len(cards) == 1
    assert cards[0]["presentation"] == "limitation"
    assert cards[0]["browser_display_name"] == main.R2SCAN_DISPERSION_LIMITATION_TITLE
    assert "underbound" in cards[0]["browser_summary"]


def test_a_pbesol_phonon_plan_shows_the_dispersion_limitation():
    # v2.0.0 kept the actionable consideration on its PBE phonon plan (automatic D3(BJ));
    # no PBEsol stage receives a dispersion correction (spec section 13).
    cards = _rendered_dispersion(desired_output_workflow_spec("phonons"))
    assert len(cards) == 1
    assert cards[0]["presentation"] == "limitation"
    assert "neither to its r2SCAN standard nor to PBEsol" in cards[0]["browser_summary"]


def test_a_plan_read_from_a_pbe_record_keeps_the_dispersion_consideration():
    workflow = WorkflowSpec([StageSpec(StageType.RELAX, Theory.PBE), StageSpec(StageType.PHONON_FORCES, Theory.PBE)])
    cards = _rendered_dispersion(workflow)
    assert len(cards) == 1
    assert cards[0]["presentation"] != "limitation"
