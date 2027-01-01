from __future__ import annotations

import builtins
import json
import socket
import subprocess
from pathlib import Path

import pytest
from pymatgen.core import Lattice, Structure
from starlette.requests import Request

import main
from backend.calculations.default_treatments import (
    AUTOMATIC_APPLICATION_ADVISORY,
    AUTOMATIC_APPLICATION_APPLIED,
    DIMENSIONALITY_FAILURE_DIAGNOSTIC_CODE,
    DISPERSION_CONSIDERATION_ID,
    DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID,
    SOC_CONSIDERATION_ID,
    SPIN_CONSIDERATION_ID,
    automatic_default_treatment_policy,
    resolve_default_treatments,
)
from backend.calculations.models import Modifier, StageSpec, StageType, Theory, WorkflowSpec
from backend.calculations.registry import (
    CalculationValidationError,
    desired_output_workflow_spec,
)
from backend.generated_inputs import preview_generated_inputs
from backend.parser import parse_structure
from backend.structure_dimensionality import ANALYSIS_FAILED, StructureDimensionalityObservation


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
2.87
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Fe
1
direct
0.0 0.0 0.0
"""

SNS2_POSCAR = """SnS2
1.0
3.648 0.0 0.0
-1.824 3.159 0.0
0.0 0.0 5.899
Sn S
1 2
direct
0.0 0.0 0.0
0.3333333333333333 0.6666666666666666 0.25
0.6666666666666666 0.3333333333333333 0.75
"""

FES2_LAYERED_POSCAR = """FeS2
1.0
3.648 0.0 0.0
-1.824 3.159 0.0
0.0 0.0 5.899
Fe S
1 2
direct
0.0 0.0 0.0
0.3333333333333333 0.6666666666666666 0.25
0.6666666666666666 0.3333333333333333 0.75
"""

EU_POSCAR = """Eu
4.6
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Eu
1
direct
0.0 0.0 0.0
"""


def request(path: str = "/build-calculation") -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": [],
        }
    )


def structure_for_symbols(symbols: list[str]) -> Structure:
    return Structure(
        Lattice.cubic(max(5, len(symbols) + 3)),
        symbols,
        [
            [
                (index * 0.173) % 1,
                (index * 0.317) % 1,
                (index * 0.463) % 1,
            ]
            for index, _ in enumerate(symbols)
        ],
    )


def resolved_workflow(desired_output: str, poscar: str) -> WorkflowSpec:
    result = resolve_default_treatments(
        parse_structure(poscar),
        desired_output_workflow_spec(desired_output),
        desired_output=desired_output,
    )
    return result.resolved_workflow


def signature(workflow: WorkflowSpec) -> list[tuple[str, str, tuple[str, ...]]]:
    return [
        (
            stage.stage_type.value,
            stage.theory.value,
            tuple(sorted(modifier.value for modifier in stage.modifiers)),
        )
        for stage in workflow.stages
    ]


def stage_options(workflow: WorkflowSpec) -> list[dict]:
    return [dict(stage.options or {}) for stage in workflow.stages]


def stage_sections(incar: str) -> list[str]:
    if "# Stage " not in incar:
        return [incar]
    return [
        "# Stage " + section
        for section in incar.split("# Stage ")[1:]
    ]


def build_route(
    poscar: str,
    *,
    workflow: str,
    workflow_spec: WorkflowSpec | None = None,
):
    return main.build_workflow(
        request(),
        structure=poscar,
        fmt="poscar",
        purpose=None,
        theory=None,
        modifiers=None,
        cpus=None,
        memory_gb=None,
        walltime=None,
        queue=None,
        workflow_spec_json=(
            json.dumps(workflow_spec.to_dict(), sort_keys=True)
            if workflow_spec is not None
            else None
        ),
        workflow=workflow,
        method=None,
    )


def test_si_desired_output_static_has_only_always_on_spin_and_is_deterministic():
    structure = parse_structure(SI_POSCAR)
    base = desired_output_workflow_spec("energy_only")
    base_before = base.to_dict()
    structure_before = structure.as_dict()

    first = resolve_default_treatments(structure, base, desired_output="energy_only")
    second = resolve_default_treatments(structure, base, desired_output="energy_only")

    assert first == second
    # Policy v8: spin polarisation is always on, so Si is spin-polarised too.
    assert [treatment.consideration_id for treatment in first.applied_treatments] == [
        SPIN_CONSIDERATION_ID
    ]
    assert first.advisory_consideration_ids == ()
    # BMD standard 3: energy_only is the r2SCAN static (v1.11.0: PBE).
    assert signature(first.resolved_workflow) == [("static", "r2scan", ("spin_polarized",))]
    assert base.to_dict() == base_before
    assert structure.as_dict() == structure_before

    preview = preview_generated_inputs(
        structure,
        first.resolved_workflow,
        resources={"ntasks": 24},
    )
    assert "ISPIN = 2" in preview["incar"]
    assert "MAGMOM = 2*0.6" in preview["incar"]
    assert "IVDW" not in preview["incar"]


@pytest.mark.parametrize(
    ("desired_output", "expected"),
    [
        # BMD standard 3: r2SCAN static (v1.11.0: PBE static).
        (
            "energy_only",
            [("static", "r2scan", ("spin_polarized",))],
        ),
        # BMD standard 3: PBEsol pre-relax + r2SCAN relax (v1.11.0: PBE two-pass).
        (
            "relaxed_structure",
            [
                ("relax", "pbesol", ("spin_polarized",)),
                ("relax", "r2scan", ("spin_polarized",)),
            ],
        ),
        # r2SCAN spec PR 7: HSE06 on the r2SCAN standard's geometry (v1.11.0:
        # the PBE two-pass relaxation).
        (
            "electronic_dos",
            [
                ("relax", "pbesol", ("spin_polarized",)),
                ("relax", "r2scan", ("spin_polarized",)),
                ("static", "hse06", ("spin_polarized",)),
                ("dos", "hse06", ("spin_polarized",)),
            ],
        ),
        (
            "electronic_band_structure",
            [
                ("relax", "pbesol", ("spin_polarized",)),
                ("relax", "r2scan", ("spin_polarized",)),
                ("static", "hse06", ("spin_polarized",)),
                ("band_structure", "hse06", ("spin_polarized",)),
            ],
        ),
    ],
)
def test_spin_consideration_applies_to_current_desired_outputs(desired_output, expected):
    workflow = resolved_workflow(desired_output, FE_POSCAR)

    assert signature(workflow) == expected


@pytest.mark.parametrize(
    ("desired_output", "expected"),
    [
        # policy 9: no D3 on the r2SCAN standard, which has no PBE stage
        # (v1.11.0: dispersion on the PBE static).
        (
            "energy_only",
            [("static", "r2scan", ("spin_polarized",))],
        ),
        # policy 9: no D3 on the PBEsol/r2SCAN relaxations (v1.11.0: dispersion
        # on both PBE passes).
        (
            "relaxed_structure",
            [
                ("relax", "pbesol", ("spin_polarized",)),
                ("relax", "r2scan", ("spin_polarized",)),
            ],
        ),
        # r2SCAN spec PR 7: no PBE stage, so no D3 (v1.11.0 and PRs 4-6:
        # dispersion on both PBE passes).
        (
            "electronic_dos",
            [
                ("relax", "pbesol", ("spin_polarized",)),
                ("relax", "r2scan", ("spin_polarized",)),
                ("static", "hse06", ("spin_polarized",)),
                ("dos", "hse06", ("spin_polarized",)),
            ],
        ),
        (
            "electronic_band_structure",
            [
                ("relax", "pbesol", ("spin_polarized",)),
                ("relax", "r2scan", ("spin_polarized",)),
                ("static", "hse06", ("spin_polarized",)),
                ("band_structure", "hse06", ("spin_polarized",)),
            ],
        ),
        # The PBE phonon exception keeps D3 on the relaxation and the forces.
        (
            "phonons",
            [
                ("relax", "pbe", ("dispersion",)),
                ("relax", "pbe", ("dispersion",)),
                ("phonon_forces", "pbe", ("dispersion",)),
            ],
        ),
    ],
)
def test_dispersion_consideration_applies_only_to_bmd_pbe_stages(desired_output, expected):
    workflow = resolved_workflow(desired_output, SNS2_POSCAR)

    assert signature(workflow) == expected
    for stage, options in zip(workflow.stages, stage_options(workflow)):
        # The BMD Standard Geometry Relaxation marks its passes, and (BMD
        # standard 3) the r2SCAN standard marks its MP24 job; nothing else is added.
        options = {
            key: value
            for key, value in options.items()
            if key not in {"geometry_relaxation", "r2scan_standard"}
        }
        if Modifier.DISPERSION in stage.modifiers:
            assert options == {"dispersion": {"method": "dftd3-bj"}}
        else:
            assert options == {}


def test_a_layered_magnetic_structure_gets_spin_and_no_dispersion_on_hse06():
    # r2SCAN spec PR 7: Electronic DOS has no PBE stage, so a layered FeS2
    # gets always-on spin and no D3 anywhere. v1.11.0 and PRs 4-6 composed
    # spin with D3 on its two PBE passes (test_spin_and_dispersion_compose_
    # without_overwriting_stage_modifiers); since the phonon workflow is
    # non-magnetic, no Desired Output composes the two any more.
    workflow = resolved_workflow("electronic_dos", FES2_LAYERED_POSCAR)

    assert signature(workflow) == [
        ("relax", "pbesol", ("spin_polarized",)),
        ("relax", "r2scan", ("spin_polarized",)),
        ("static", "hse06", ("spin_polarized",)),
        ("dos", "hse06", ("spin_polarized",)),
    ]

    from backend.calculations.geometry_relaxation import freeze_potcar_records

    structure = parse_structure(FES2_LAYERED_POSCAR)
    preview = preview_generated_inputs(
        structure,
        freeze_potcar_records(structure, workflow, potcar_functional="PBE_64"),
        resources={"ntasks": 24},
    )
    sections = stage_sections(preview["incar"])
    assert len(sections) == 4
    assert all("ISPIN = 2" in section for section in sections)
    assert all("IVDW" not in section for section in sections)


def test_automatic_resolution_changes_the_actual_generated_vasp_inputs():
    fe_workflow = resolved_workflow("energy_only", FE_POSCAR)
    fe_preview = preview_generated_inputs(
        parse_structure(FE_POSCAR),
        fe_workflow,
        resources={"ntasks": 24},
    )
    assert "ISPIN = 2" in fe_preview["incar"]
    assert "MAGMOM = 1*5.0" in fe_preview["incar"]

    # D3 reaches the PBE relaxation of the phonon exception; the r2SCAN
    # standard never takes it (v1.11.0: energy_only, PBE static with
    # IVDW = 12; PRs 4-6: the PBE relaxations of the electronic DOS).
    from backend.calculations.geometry_relaxation import freeze_potcar_records

    sns2 = parse_structure(SNS2_POSCAR)
    sns2_workflow = resolved_workflow("phonons", SNS2_POSCAR)
    sns2_preview = preview_generated_inputs(
        sns2,
        freeze_potcar_records(sns2, sns2_workflow, potcar_functional="PBE_64"),
        resources={"ntasks": 24},
    )
    assert "IVDW = 12" in stage_sections(sns2_preview["incar"])[0]
    hse_preview = preview_generated_inputs(
        sns2,
        resolved_workflow("electronic_dos", SNS2_POSCAR),
        resources={"ntasks": 24},
    )
    assert "ISPIN = 2" in hse_preview["incar"]
    assert "MAGMOM = 3*0.6" in hse_preview["incar"]
    assert "IVDW" not in hse_preview["incar"]
    r2scan_preview = preview_generated_inputs(
        sns2,
        resolved_workflow("energy_only", SNS2_POSCAR),
        resources={"ntasks": 24},
    )
    assert "IVDW" not in r2scan_preview["incar"]


def test_soc_is_applied_automatically_with_spin_for_desired_output():
    response = build_route(EU_POSCAR, workflow="energy_only")
    context = response.context
    considerations = context["method_considerations"]["considerations"]

    assert response.status_code == 200
    assert [
        consideration["id"]
        for consideration in considerations
    ] == [SPIN_CONSIDERATION_ID, SOC_CONSIDERATION_ID]
    assert considerations[0]["automatic_application_state"] == AUTOMATIC_APPLICATION_APPLIED
    assert considerations[1]["automatic_application_state"] == AUTOMATIC_APPLICATION_APPLIED
    assert context["selected_workflow"]["stages"][0]["modifiers"] == ["soc", "spin_polarized"]
    assert "LSORBIT = True" in context["generated_inputs"]["incar"]
    assert context["generated_inputs"]["vasp_executable"] == "vasp_ncl"
    rendered = response.template.render(context)
    assert "Spin Polarisation applied" in rendered
    assert "Spin-Orbit Coupling (SOC) applied" in rendered
    assert "Suggested to activate the Spin-Orbit Coupling" not in rendered


@pytest.mark.parametrize(
    ("poscar", "consideration_id", "forbidden_modifier"),
    [
        (FE_POSCAR, SPIN_CONSIDERATION_ID, "spin_polarized"),
        (SNS2_POSCAR, DISPERSION_CONSIDERATION_ID, "dispersion"),
        (EU_POSCAR, SPIN_CONSIDERATION_ID, "spin_polarized"),
    ],
)
def test_custom_workflow_is_not_automatically_mutated(poscar, consideration_id, forbidden_modifier):
    # Decision D1: a Custom PBEsol static must precede a PBEsol DOS (PBE until
    # v3.0.0, now a retired theory; v1.11.0: a lone
    # Custom PBE static, now refused).
    workflow = WorkflowSpec(
        [StageSpec(StageType.STATIC, Theory.PBESOL), StageSpec(StageType.DOS, Theory.PBESOL)],
        recipe="custom",
    )
    before = workflow.to_dict()

    response = build_route(poscar, workflow="custom", workflow_spec=workflow)

    assert response.status_code == 200
    assert response.context["selected_workflow"]["desired_output"] == "custom"
    assert response.context["selected_workflow"]["stages"][0]["modifiers"] == []
    assert response.context["selected_workflow"]["stages"][1]["modifiers"] == []
    assert forbidden_modifier not in json.dumps(
        response.context["selected_workflow"],
        sort_keys=True,
    )
    consideration = next(
        item
        for item in response.context["method_considerations"]["considerations"]
        if item["id"] == consideration_id
    )
    assert consideration["automatic_application_state"] == AUTOMATIC_APPLICATION_ADVISORY
    assert "Suggested to activate" in response.template.render(response.context)
    assert workflow.to_dict() == before


def test_desired_output_ignores_stale_manual_modifier_json_for_current_structure():
    stale_spin_workflow = WorkflowSpec(
        [
            StageSpec(
                StageType.STATIC,
                Theory.PBE,
                {Modifier.SPIN_POLARIZED},
            )
        ],
        recipe="energy_only",
    )

    response = build_route(
        SI_POSCAR,
        workflow="energy_only",
        workflow_spec=stale_spin_workflow,
    )

    assert response.status_code == 200
    assert response.context["selected_workflow"]["desired_output"] == "energy_only"
    # The stale JSON is ignored; the current policy (always-on spin) decides.
    assert response.context["selected_workflow"]["stages"][0]["modifiers"] == ["spin_polarized"]
    assert "ISPIN = 2" in response.context["generated_inputs"]["incar"]


def test_changing_structure_recomputes_from_base_recipe_without_stale_modifiers():
    # The phonon exception, whose PBE stages take structure-dependent D3
    # (v1.11.0: energy_only, now r2SCAN without D3; PRs 4-6: the electronic
    # DOS, now on the r2SCAN standard's geometry).
    base = desired_output_workflow_spec("phonons")

    si = resolve_default_treatments(parse_structure(SI_POSCAR), base)
    sns2 = resolve_default_treatments(parse_structure(SNS2_POSCAR), base)
    si_again = resolve_default_treatments(parse_structure(SI_POSCAR), base)

    assert signature(sns2.resolved_workflow) == [
        ("relax", "pbe", ("dispersion",)),
        ("relax", "pbe", ("dispersion",)),
        ("phonon_forces", "pbe", ("dispersion",)),
    ]
    plain = [("relax", "pbe", ()), ("relax", "pbe", ()), ("phonon_forces", "pbe", ())]
    assert signature(si.resolved_workflow) == plain
    assert signature(si_again.resolved_workflow) == plain


def test_changing_desired_output_recomputes_stage_applicability_from_base_recipe():
    structure = parse_structure(SNS2_POSCAR)

    dos = resolve_default_treatments(
        structure,
        desired_output_workflow_spec("electronic_dos"),
        desired_output="electronic_dos",
    )
    phonons = resolve_default_treatments(
        structure,
        desired_output_workflow_spec("phonons"),
        desired_output="phonons",
    )

    # r2SCAN spec PR 7: the electronic DOS has no PBE stage, so only spin is
    # applied (v1.11.0 and PRs 4-6: also D3 on stages 1 and 2).
    assert [treatment.consideration_id for treatment in dos.applied_treatments] == [SPIN_CONSIDERATION_ID]
    assert dos.applied_treatments[0].stage_indices == (1, 2, 3, 4)
    # The non-magnetic PBE phonon workflow: D3 on every stage, no spin.
    assert [treatment.consideration_id for treatment in phonons.applied_treatments] == [DISPERSION_CONSIDERATION_ID]
    assert phonons.applied_treatments[0].stage_indices == (1, 2, 3)


def dimensionality_failure(_structure):
    return StructureDimensionalityObservation(
        status=ANALYSIS_FAILED,
        dimensionality=None,
        reason="test failure",
    )


def unreachable(*args, **kwargs):
    raise AssertionError("dimensionality failure must stop before preview or remote work")


def test_managed_resolution_fails_closed_without_io_network_execution(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("automatic treatment resolution must stay local and pure")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(Path, "write_text", forbidden)
    monkeypatch.setattr(Path, "write_bytes", forbidden)
    monkeypatch.setattr(
        "backend.calculations.method_considerations.observe_structure_dimensionality",
        dimensionality_failure,
    )

    with pytest.raises(CalculationValidationError) as excinfo:
        resolve_default_treatments(
            structure_for_symbols(["Fe"]),
            desired_output_workflow_spec("energy_only"),
            desired_output="energy_only",
        )

    diagnostic = excinfo.value.diagnostic
    assert diagnostic["code"] == DIMENSIONALITY_FAILURE_DIAGNOSTIC_CODE
    assert diagnostic["policy"] == "fail_closed"
    assert diagnostic["desired_output"] == "energy_only"
    assert diagnostic["observation"]["status"] == ANALYSIS_FAILED
    assert diagnostic["observation"]["dimensionality"] is None
    assert diagnostic["observation"]["reason"] == "test failure"
    assert diagnostic["observation"]["method"]["id"] == (
        "pymatgen.crystalnn_larsen_dimensionality"
    )
    assert "could not determine" in excinfo.value.message
    assert "Custom workflow" in excinfo.value.suggestion


def test_custom_workflow_remains_advisory_when_dimensionality_analysis_fails(monkeypatch):
    monkeypatch.setattr(
        "backend.calculations.method_considerations.observe_structure_dimensionality",
        dimensionality_failure,
    )
    # Decision D1: a Custom PBEsol static must precede a PBEsol DOS (PBE until
    # v3.0.0, now a retired theory; v1.11.0: a lone
    # Custom PBE static, now refused).
    workflow = WorkflowSpec(
        [StageSpec(StageType.STATIC, Theory.PBESOL), StageSpec(StageType.DOS, Theory.PBESOL)],
        recipe="custom",
    )

    response = build_route(SI_POSCAR, workflow="custom", workflow_spec=workflow)

    assert response.status_code == 200
    assert response.context["selected_workflow"]["stages"][0]["modifiers"] == []
    # Only the always-on spin consideration remains, as advice for Custom.
    assert [
        item["id"] for item in response.context["method_considerations"]["considerations"]
    ] == [SPIN_CONSIDERATION_ID]
    assert response.context["method_considerations"]["considerations"][0][
        "automatic_application_state"
    ] == AUTOMATIC_APPLICATION_ADVISORY
    assert "ISPIN = 1" in response.context["generated_inputs"]["incar"]
    assert not response.context.get("calculation_error")
    assert "IVDW" not in response.context["generated_inputs"]["incar"]


def _managed_identity() -> tuple[dict, str]:
    context = build_route(SI_POSCAR, workflow="energy_only").context
    return context["submission_spec"]["submission"], context["selected_workflow"]["json"]


def _prepare_managed(identity: dict, workflow_spec_json: str):
    return main.prepare_remote(
        request("/prepare-remote"),
        structure=SI_POSCAR,
        fmt="poscar",
        purpose=None,
        theory=None,
        modifiers=None,
        cpus=None,
        memory_gb=None,
        walltime=None,
        queue=None,
        created_at=None,
        submission_attempt_id=identity["attempt_id"],
        submission_identity_token=identity["identity_token"],
        workflow_spec_json=workflow_spec_json,
        workflow="energy_only",
        method=None,
    )


def _submit_managed(identity: dict, workflow_spec_json: str):
    return main.submit_workflow(
        request("/submit"),
        structure=SI_POSCAR,
        fmt="poscar",
        purpose=None,
        theory=None,
        modifiers=None,
        cpus=None,
        memory_gb=None,
        walltime=None,
        queue=None,
        created_at=None,
        submission_attempt_id=identity["attempt_id"],
        submission_identity_token=identity["identity_token"],
        remote_prepared="true",
        workflow_spec_json=workflow_spec_json,
        workflow="energy_only",
        method=None,
    )


def test_managed_routes_stop_before_preview_preparation_or_submission(monkeypatch):
    identity, workflow_spec_json = _managed_identity()
    monkeypatch.setattr(
        "backend.calculations.method_considerations.observe_structure_dimensionality",
        dimensionality_failure,
    )
    monkeypatch.setattr(main, "build_submission_state_from_structure", unreachable)
    monkeypatch.setattr(main, "prepare_remote_submission", unreachable)
    monkeypatch.setattr(main, "submit_remote_workflow", unreachable)

    responses = (
        build_route(SI_POSCAR, workflow="energy_only"),
        _prepare_managed(identity, workflow_spec_json),
        _submit_managed(identity, workflow_spec_json),
    )

    for response in responses:
        assert response.status_code == 400
        error = response.context["calculation_error"]
        assert "dimensionality analysis failed" in error["message"]
        assert error["diagnostic"]["code"] == DIMENSIONALITY_FAILURE_DIAGNOSTIC_CODE
        assert error["diagnostic"]["observation"]["status"] == ANALYSIS_FAILED
        assert error["diagnostic"]["observation"]["reason"] == "test failure"
        assert "not_applicable" not in json.dumps(error, sort_keys=True)
        assert not response.context.get("generated_inputs")
        assert not response.context.get("submission_spec")
        assert "could not determine" in response.template.render(response.context)


def test_automatic_default_treatment_policy_is_json_safe_and_contract_focused():
    policy = automatic_default_treatment_policy()

    assert json.loads(json.dumps(policy, sort_keys=True)) == policy
    assert policy["applies_to"]["workflow_mode"] == "bmd_managed_desired_output"
    assert policy["applies_to"]["custom_workflow"] == "preserved_without_automatic_changes"
    assert policy["failure_policy"]["dimensionality_analysis"] == {
        "status": ANALYSIS_FAILED,
        "action": "reject_before_preview_preparation_or_submission",
        "diagnostic_code": DIMENSIONALITY_FAILURE_DIAGNOSTIC_CODE,
    }
    assert [treatment["consideration_id"] for treatment in policy["treatments"]] == [
        SPIN_CONSIDERATION_ID,
        DISPERSION_CONSIDERATION_ID,
        DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID,
        SOC_CONSIDERATION_ID,
        "dftu.mp_oxide_fluoride",
    ]
    for dispersion in policy["treatments"][1:3]:
        assert dispersion["method"] == "dftd3-bj"
        assert dispersion["incar_effect"] == {"IVDW": 12}
    assert policy["treatments"][3]["excluded_stage_types"] == ["relax"]
    assert policy["treatments"][3]["executable"] == "vasp_ncl"
    assert policy["treatments"][4]["excluded_theories"] == ["hse06"]
    assert policy["advisory_only"] == []
