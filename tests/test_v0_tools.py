"""V0 tools (r2SCAN standard specification, PR 8), planning only.

Two tools for the V0 validation set:

- per-site starting magnetic moments, a plain structure-input field of the
  website and the Machine API, recorded in the plan (NiO and MnO AFM-II);
- Machine API validation plans: the Relaxed Energy workflow with every job's
  KSPACING scaled (the Au/Cu KSPACING check). They are labelled "not the BMD
  standard", never offered on the website and never unlock a phase diagram.

Preparation and submission are intercepted before any remote work; nothing
here contacts POWER.
"""

from __future__ import annotations

import pytest

import main
from backend.calculations import validation_plans
from backend.parser import (
    STARTING_MOMENTS_KEY,
    StructureValidationError,
    parse_starting_moments,
    parse_structure,
    starting_moments_text,
    structure_from_spec,
    with_starting_moments,
)
from compute_api.execution import request_sha256
from compute_api.schemas import parse_execution_request, parse_plan_request
from phase_diagram.source_run import LockedError, relaxation_location
from publication_methods.context import _labelled_validation_methods, with_methods
from test_custom_workflow_identity import _build_form_fields, _form_fields, _post, _quiet, _render, _request
from test_custom_workflow_identity import intercepted  # noqa: F401  (pytest fixture)
from test_machine_api import NIO_POSCAR, client, custom_stage, plan_body, post_plan, tokens  # noqa: F401

AU_POSCAR = """Au
4.08
0.0 0.5 0.5
0.5 0.0 0.5
0.5 0.5 0.0
Au
1
direct
0.0 0.0 0.0
"""

# Rock-salt NiO in the AFM-II cell: Ni moments alternate along [111].
NIO_AFM_POSCAR = """NiO AFM-II
4.17
1.0 0.5 0.5
0.5 1.0 0.5
0.5 0.5 1.0
Ni O
2 2
direct
0.0 0.0 0.0
0.5 0.5 0.5
0.25 0.25 0.25
0.75 0.75 0.75
"""


def _settings(response_json):
    return [stage["incar"]["settings"] for stage in response_json["scientific_inputs"]["stages"]]


# --------------------------------------------------------------- starting moments: parsing


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2 -2 0 0", (2.0, -2.0, 0.0, 0.0)),
        ("2, -2,0 ,0", (2.0, -2.0, 0.0, 0.0)),
        ([2, -2.5, 0], (2.0, -2.5, 0.0)),
        ("", None),
        (None, None),
        ("   ", None),
    ],
)
def test_starting_moments_parse(value, expected):
    assert parse_starting_moments(value) == expected


@pytest.mark.parametrize("value", ["2 x 0", [True, 1.0], [1.0, float("nan")], "1 inf", [1.0, "2"]])
def test_malformed_starting_moments_are_refused(value):
    with pytest.raises(StructureValidationError):
        parse_starting_moments(value)


def test_starting_moments_become_the_magmom_site_property():
    structure = parse_structure(NIO_AFM_POSCAR, "poscar")
    moved = with_starting_moments(structure, "2 -2 0 0")
    assert moved.site_properties["magmom"] == [2.0, -2.0, 0.0, 0.0]
    assert "magmom" not in structure.site_properties  # the parsed structure is not changed
    assert with_starting_moments(structure, "") is structure
    with pytest.raises(StructureValidationError, match="3 starting magnetic moments .* 4 sites"):
        with_starting_moments(structure, "2 -2 0")
    assert starting_moments_text("2,-2, 0 0") == "2 -2 0 0"


def test_structure_from_spec_applies_recorded_moments():
    spec = {"type": "pasted_text", "format": "poscar", "text": NIO_AFM_POSCAR, STARTING_MOMENTS_KEY: [2, -2, 0, 0]}
    assert structure_from_spec(spec).site_properties["magmom"] == [2.0, -2.0, 0.0, 0.0]
    spec.pop(STARTING_MOMENTS_KEY)
    assert "magmom" not in structure_from_spec(spec).site_properties


# --------------------------------------------------------------- starting moments: Machine API


def test_api_starting_moments_set_the_first_magmom_of_every_stage(client, tokens):
    body = plan_body(NIO_AFM_POSCAR, desired_output="relaxed_energy")
    default = post_plan(client, tokens["plan"], body)
    assert default.status_code == 200, default.text
    body["structure"]["starting_magnetic_moments"] = [2, -2, 0, 0]
    response = post_plan(client, tokens["plan"], body)
    assert response.status_code == 200, response.text
    assert [settings["MAGMOM"] for settings in _settings(response.json())] == [[2.0, -2.0, 0.0, 0.0]] * 3
    assert [settings["MAGMOM"] for settings in _settings(default.json())] != [[2.0, -2.0, 0.0, 0.0]] * 3
    assert response.json()["plan_digest"] != default.json()["plan_digest"]


@pytest.mark.parametrize(
    ("moments", "status", "needle"),
    [
        ([2, -2, 0], 422, "3 starting magnetic moments were given for a structure of 4 sites"),
        ([True, 1, 0, 0], 422, "must_be_list_of_numbers"),
        ([], 422, "must_be_list_of_numbers"),
        ("2 -2 0 0", 422, "must_be_list_of_numbers"),
    ],
)
def test_api_refuses_malformed_starting_moments(client, tokens, moments, status, needle):
    body = plan_body(NIO_AFM_POSCAR, desired_output="relaxed_energy")
    body["structure"]["starting_magnetic_moments"] = moments
    response = post_plan(client, tokens["plan"], body)
    assert response.status_code == status
    assert needle in response.text


def test_schema_records_the_new_fields_only_when_given():
    plain = parse_plan_request(plan_body(AU_POSCAR, desired_output="relaxed_energy"))
    assert plain.starting_magnetic_moments is None and plain.validation_kspacing_factor is None
    body = plan_body(AU_POSCAR, desired_output="relaxed_energy")
    body["structure"]["starting_magnetic_moments"] = [1]
    body["validation"] = {"kspacing_factor": 0.9}
    parsed = parse_plan_request(body)
    assert parsed.starting_magnetic_moments == (1.0,) and parsed.validation_kspacing_factor == 0.9


def test_request_hash_is_unchanged_without_the_new_fields():
    # Idempotency keys of existing requests must not move (v1.11.0 hashes).
    body = {**plan_body(AU_POSCAR, desired_output="relaxed_energy"), "expected_plan_digest": "sha256:" + "0" * 64, "submit": False}
    before = request_sha256(parse_execution_request(body))
    body["structure"]["starting_magnetic_moments"] = [1]
    assert request_sha256(parse_execution_request(body)) != before
    body["structure"].pop("starting_magnetic_moments")
    body["validation"] = {"kspacing_factor": 0.9}
    assert request_sha256(parse_execution_request(body)) != before
    body.pop("validation")
    assert request_sha256(parse_execution_request(body)) == before


# --------------------------------------------------------------- starting moments: website


def _build_with_moments(structure, moments, workflow="relaxed_energy"):
    response = _quiet(
        main.build_workflow,
        _request("/build-workflow"),
        structure=structure,
        fmt="poscar",
        purpose=None,
        theory=None,
        modifiers=None,
        workflow_spec_json=None,
        workflow=workflow,
        method=None,
        cpus="",
        memory_gb="",
        walltime="",
        queue=None,
        starting_magnetic_moments=moments,
    )
    assert response.status_code == 200, response.context.get("calculation_error")
    return response


def test_website_records_moments_through_update_prepare_and_submit(intercepted):  # noqa: F811
    built = _build_with_moments(NIO_AFM_POSCAR, "2, -2, 0, 0")
    spec = built.context["submission_spec"]
    assert spec["flow_spec"]["structure"][STARTING_MOMENTS_KEY] == [2.0, -2.0, 0.0, 0.0]
    html = _render(built)
    assert "data-starting-magnetic-moments" in html and "2 -2 0 0" in html

    # Update Calculation re-posts the moments with the structure.
    update = _build_form_fields(html)
    assert update.get("starting_magnetic_moments") in (None, "2 -2 0 0")
    prepare_fields = _form_fields(html, "/prepare-remote")
    assert prepare_fields["starting_magnetic_moments"] == "2 -2 0 0"
    prepared = _post(main.prepare_remote, prepare_fields, starting_magnetic_moments=prepare_fields["starting_magnetic_moments"])
    assert prepared.status_code == 200, prepared.context.get("calculation_error")
    assert intercepted["prepared"]["flow_spec"]["structure"][STARTING_MOMENTS_KEY] == [2.0, -2.0, 0.0, 0.0]

    submit_fields = _form_fields(_render(prepared), "/submit")
    assert submit_fields["starting_magnetic_moments"] == "2 -2 0 0"
    _post(main.submit_workflow, submit_fields, starting_magnetic_moments=submit_fields["starting_magnetic_moments"], remote_prepared="true")
    assert intercepted["submitted"]["flow_spec"]["structure"][STARTING_MOMENTS_KEY] == [2.0, -2.0, 0.0, 0.0]


def test_website_plan_without_moments_records_none():
    built = _build_with_moments(NIO_AFM_POSCAR, None)
    assert STARTING_MOMENTS_KEY not in built.context["submission_spec"]["flow_spec"]["structure"]
    assert "data-starting-magnetic-moments" not in _render(built)


def test_website_reports_a_wrong_moment_count():
    response = _quiet(
        main.build_workflow,
        _request("/build-workflow"),
        structure=NIO_AFM_POSCAR,
        fmt="poscar",
        purpose=None,
        theory=None,
        modifiers=None,
        workflow_spec_json=None,
        workflow="relaxed_energy",
        method=None,
        cpus="",
        memory_gb="",
        walltime="",
        queue=None,
        starting_magnetic_moments="2 -2",
    )
    assert "2 starting magnetic moments were given for a structure of 4 sites" in _render(response)


def test_front_page_offers_the_moments_field_but_no_validation():
    chooser = _render(_quiet(main.home, _request("/")))
    structure_page = main.templates.get_template("index.html").render(main.page_context())
    assert 'name="starting_magnetic_moments"' in structure_page
    for html in (chooser, structure_page):
        assert "kspacing_factor" not in html and "data-validation-run" not in html
        assert "validation plan" not in html.lower()


# --------------------------------------------------------------- validation plans


def _validation_body(factor=0.9, desired_output="relaxed_energy", structure=AU_POSCAR):
    body = plan_body(structure, desired_output=desired_output)
    body["validation"] = {"kspacing_factor": factor}
    return body


def test_validation_plan_scales_kspacing_on_every_job_and_is_labelled(client, tokens):
    standard = post_plan(client, tokens["plan"], plan_body(AU_POSCAR, desired_output="relaxed_energy")).json()
    response = post_plan(client, tokens["plan"], _validation_body())
    assert response.status_code == 200, response.text
    validation = response.json()
    # A metal: MP24's KSPACING is 0.22 1/A, so 0.9 x 0.22 = 0.198.
    assert [settings["KSPACING"] for settings in _settings(standard)] == [0.22] * 3
    assert [settings["KSPACING"] for settings in _settings(validation)] == [0.198] * 3
    # Nothing else moves: the same functionals (PBEsol pre-relax, r2SCAN relax and static).
    for scaled, plain in zip(_settings(validation), _settings(standard)):
        assert {k: v for k, v in scaled.items() if k != "KSPACING"} == {k: v for k, v in plain.items() if k != "KSPACING"}
    assert validation["validation"] == {
        "policy": "bmd_compute.validation_kspacing",
        "version": 1,
        "kspacing_factor": 0.9,
        "label": "not the BMD standard",
    }
    assert "validation" not in standard
    assert validation["plan_digest"] != standard["plan_digest"]


@pytest.mark.parametrize(
    ("body", "needle"),
    [
        (_validation_body(1.1), "reruns a metal coarser than 0.22"),
        (_validation_body(1.0), "validation_factor_unsupported"),
        (_validation_body(desired_output="energy_only"), "validation_requires_relaxed_energy"),
        (_validation_body("0.9"), "must_be_number"),
        ({**plan_body(AU_POSCAR, desired_output="relaxed_energy"), "validation": {"kspacing_factor": 0.9, "x": 1}}, "validation"),
    ],
    ids=["coarser_ruled_out_by_kspacing_metal_handler", "factor_one", "other_desired_output", "string", "closed_keys"],
)
def test_validation_plan_refusals(client, tokens, body, needle):
    response = post_plan(client, tokens["plan"], body)
    assert response.status_code == 422, response.text
    assert needle in response.text


def test_validation_option_cannot_be_injected_in_a_custom_workflow(client, tokens):
    stage = {**custom_stage("relax", "r2scan"), "options": {"validation": {"kspacing_factor": 0.9}}}
    response = post_plan(client, tokens["plan"], plan_body(AU_POSCAR, custom={"stages": [stage]}))
    assert response.status_code == 422, response.text


def test_validation_generator_scales_the_runtime_input_sets():
    from backend.calculations import r2scan_standard

    workflow = validation_plans.apply(main.desired_output_workflow_spec("relaxed_energy"), 0.9)
    assert validation_plans.workflow_record(workflow)["kspacing_factor"] == 0.9
    structure = parse_structure(AU_POSCAR, "poscar")
    for stage in workflow.stages:
        generator = r2scan_standard.input_set_generator(stage, ncore=None, magmom_structure=structure)
        assert generator.kspacing_factor == 0.9
        assert generator.get_input_set(structure, potcar_spec=True).incar["KSPACING"] == pytest.approx(0.198)


def test_validation_run_cannot_unlock_a_phase_diagram():
    workflow = validation_plans.apply(main.desired_output_workflow_spec("relaxed_energy"), 0.9)
    spec = {"flow_spec": {"workflow_spec": workflow.to_dict()}, "paths": {"run_dir": "/bmd/run"}}
    with pytest.raises(LockedError, match="validation run"):
        relaxation_location(spec)


def test_validation_results_and_methods_say_not_the_bmd_standard():
    workflow = validation_plans.apply(main.desired_output_workflow_spec("relaxed_energy"), 0.9)
    spec = {"flow_spec": {"workflow_spec": workflow.to_dict()}}
    result = with_methods({"status": "running"}, None, spec)
    assert result["validation"]["label"] == "not the BMD standard"
    methods = _labelled_validation_methods(
        {"status": "complete", "paragraphs": ["Body."], "text": "Body."}, result["validation"]
    )
    assert methods["paragraphs"][0].startswith("Validation run, not the BMD standard")
    assert "multiplied by 0.9" in methods["text"] and methods["text"].endswith("Body.")
    standard = {"flow_spec": {"workflow_spec": main.desired_output_workflow_spec("relaxed_energy").to_dict()}}
    assert "validation" not in with_methods({"status": "running"}, None, standard)


def test_results_page_shows_the_validation_label():
    page = main.templates.get_template("index.html").render(
        main.page_context(
            results_summary={"status": "running", "validation": validation_plans.spec_record(
                {"flow_spec": {"workflow_spec": validation_plans.apply(
                    main.desired_output_workflow_spec("relaxed_energy"), 0.9).to_dict()}}
            )},
        )
    )
    assert "data-validation-run" in page and "not the BMD standard" in page
