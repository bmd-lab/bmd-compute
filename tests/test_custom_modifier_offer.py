"""What a Custom stage card offers, and what the server refuses (v3.0.0).

No new calculation takes DFT+U or a van der Waals correction (r2SCAN spec
sections 4.1, 4.2 and 13, decision A4). Until v3.0.0 every Custom stage card
showed both checkboxes, enabled (offered for PBE stages); validation refused
them on r2SCAN, PBEsol and HSE06 stages ("... is not available with ...").
"""

from __future__ import annotations

import pytest

import main
from backend.calculations.models import Modifier, StageSpec, StageType, Theory, WorkflowSpec
from backend.calculations.registry import (
    NEW_CALCULATION_EXCLUDED_MODIFIERS,
    CalculationValidationError,
    _supported_modifiers_for_stage,
    calculation_form_options,
    validate_workflow_spec,
)
from test_default_treatment_resolution import FE_POSCAR, SI_POSCAR, build_route

NEW_THEORIES = (Theory.PBESOL, Theory.R2SCAN, Theory.HSE06)


def test_the_custom_form_offers_no_dft_u_or_dispersion_for_any_theory():
    options = calculation_form_options()

    assert {item["value"] for item in options["stage_theories"]} == {
        theory.value for theory in NEW_THEORIES
    }
    assert [item["value"] for item in options["modifiers"]] == ["spin_polarized", "soc"]
    for theory in NEW_THEORIES:
        for stage_type in StageType:
            assert not _supported_modifiers_for_stage(stage_type, theory) & NEW_CALCULATION_EXCLUDED_MODIFIERS


def test_a_rendered_custom_page_has_no_dft_u_or_dispersion_checkbox():
    # The live v2.0.0 case: two r2SCAN Static Energy stages in Custom.
    workflow = WorkflowSpec(
        [StageSpec(StageType.STATIC, Theory.R2SCAN), StageSpec(StageType.STATIC, Theory.R2SCAN)],
        recipe="custom",
    )
    response = build_route(SI_POSCAR, workflow="custom", workflow_spec=workflow)
    html = response.template.render(response.context)

    assert response.status_code == 200
    assert "data-stage-modifier" in html
    for value in ("dft_u", "dispersion"):
        assert f'value="{value}"' not in html


@pytest.mark.parametrize("theory", NEW_THEORIES, ids=lambda theory: theory.value)
@pytest.mark.parametrize("modifier", sorted(NEW_CALCULATION_EXCLUDED_MODIFIERS, key=lambda m: m.value),
                         ids=lambda modifier: modifier.value)
def test_the_server_refuses_dft_u_and_dispersion_on_every_new_theory(theory, modifier):
    with pytest.raises(CalculationValidationError) as excinfo:
        validate_workflow_spec(
            WorkflowSpec([StageSpec(StageType.STATIC, theory, {modifier})], recipe="custom")
        )

    assert "is not available with" in excinfo.value.message
    assert "no DFT+U or van der Waals correction" in excinfo.value.suggestion
    assert "choose PBEsol" not in excinfo.value.suggestion


def test_a_custom_build_with_dft_u_on_an_r2scan_stage_is_refused():
    workflow = WorkflowSpec(
        [StageSpec(StageType.STATIC, Theory.R2SCAN, {Modifier.DFT_U})],
        recipe="custom",
    )
    response = build_route(SI_POSCAR, workflow="custom", workflow_spec=workflow)

    assert response.status_code == 400
    assert "not available with DFT+U" in response.context["calculation_error"]["message"]
    assert not response.context.get("generated_inputs")


def _spin_summary(workflow: WorkflowSpec) -> str:
    response = build_route(FE_POSCAR, workflow="custom", workflow_spec=workflow)
    assert response.status_code == 200
    (spin,) = [
        item for item in response.context["method_considerations"]["considerations"]
        if item["id"] == "spin.always_on"
    ]
    return spin["browser_summary"]


def test_the_custom_spin_advice_reads_the_selected_modifiers():
    # Live v2.0.0: "Suggested to activate the Spin Polarised Advanced Option"
    # stayed after Spin Polarised was ticked on both stages.
    def chain(modifiers):
        return WorkflowSpec(
            [
                StageSpec(StageType.STATIC, Theory.PBESOL, modifiers),
                StageSpec(StageType.DOS, Theory.PBESOL, modifiers),
            ],
            recipe="custom",
        )

    selected = _spin_summary(chain({Modifier.SPIN_POLARIZED}))
    assert "is selected on every stage of this Custom workflow" in selected
    assert "Suggested to activate" not in selected

    assert "Suggested to activate the Spin Polarised Advanced Option" in _spin_summary(chain(set()))
