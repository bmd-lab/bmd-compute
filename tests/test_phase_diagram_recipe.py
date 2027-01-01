"""The phase-diagram static recipe: always spin-polarised, never dispersion-corrected.

Policy 2 (r2SCAN spec PR 5): the static is MP24's r2SCAN static. BMD's dispersion
rule gives D3 to PBE stages only, so the dispersion triggers still fire and are
recorded, but no stage has D3 to strip; the recipe no longer strips (policy 1
did, and recorded the stripped stages as ``removed_from_stages``).
``test_no_r2scan_standard_or_phase_diagram_stage_ever_carries_d3`` catches a
regression that would give an r2SCAN stage D3.

These tests plan through BMD Compute's own planner (``main.plan_calculation_request``)
and read the generated INCAR. Spin comes from BMD's always-on spin rule and is
checked by the recipe. The no-dispersion tests run with the 2D and 0D (#101)
connectivity rules as they are, and with every dispersion trigger forced on
for every structure.
"""

from __future__ import annotations

import warnings

import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp import Poscar

import main
from backend.calculations import default_treatments, phase_diagram_recipe
from backend.calculations.method_considerations import method_consideration_payload
from backend.calculations.models import Modifier
from backend.calculations.registry import (
    BROWSER_HIDDEN_DESIRED_OUTPUTS,
    CalculationValidationError,
    desired_output_from_workflow_spec,
    _desired_output_options,
    desired_output_workflow_spec,
)
from backend.workflows import structure_triggers_spin_screen
from compute_api.projection import plan_stage_previews
from phase_diagram import planning

RECIPE = phase_diagram_recipe.RECIPE
ZERO_D = default_treatments.DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID
TWO_D = default_treatments.DISPERSION_CONSIDERATION_ID


def _fcc(symbol, a):
    return Structure(Lattice.cubic(a), [symbol] * 4, [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])


def _rocksalt():
    return Structure(
        Lattice.cubic(4.21),
        ["Mg"] * 4 + ["O"] * 4,
        [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0], [.5, .5, .5], [.5, 0, 0], [0, .5, 0], [0, 0, .5]],
    )


def _pbte():
    """Rocksalt PbTe: heavy elements (SOC) and no element of the spin screen."""

    return Structure(
        Lattice.cubic(6.46),
        ["Pb"] * 4 + ["Te"] * 4,
        [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0], [.5, .5, .5], [.5, 0, 0], [0, .5, 0], [0, 0, .5]],
    )


def _molecular_o2():
    """A model molecular oxygen solid: O2 units 1.21 A long, far apart (0D)."""

    return Structure(Lattice.orthorhombic(5.4, 3.4, 5.1), ["O", "O"], [[0, 0, 0], [0, 0, 1.21 / 5.1]])


def _chain():
    """A model 1D chain: Se atoms 2.4 A apart along c, chains 6 A apart."""

    return Structure(Lattice.tetragonal(6.0, 4.8), ["Se", "Se"], [[0, 0, 0], [0, 0, 0.5]])


def _graphite():
    return Structure(
        Lattice.hexagonal(2.46, 6.7),
        ["C"] * 4,
        [[0, 0, 0.25], [0, 0, 0.75], [1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]],
    )


def _dimensionality(structure):
    payload = method_consideration_payload(structure)
    return ((payload.get("structure_observations") or {}).get("dimensionality") or {})


def _plan(structure, desired_output=RECIPE):
    return main.plan_calculation_request(
        structure_text=Poscar(structure).get_str(), fmt="poscar", desired_output=desired_output
    )


def _final_incar(plan):
    return _stage_incar(plan, -1)


def _stage_incar(plan, index):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dict(plan_stage_previews(plan)[index]["input_set"].incar)


# From v3.0.0 no ordinary plan takes D3 (r2SCAN spec section 4.2, applied to
# PBEsol phonons by the section 13.1 note): the trigger still fires and is
# recorded here. v2.0.0 compared with Phonons, whose PBE relaxations took D3
# (the electronic DOS until r2SCAN spec PR 7; v1.11.0: relaxed_energy).
ORDINARY = "phonons"


def _no_ordinary_plan_takes_d3(structure):
    ordinary = _plan(structure, ORDINARY)
    assert not any(Modifier.DISPERSION in stage.modifiers for stage in ordinary.workflow_spec.stages)
    return ordinary


def _assert_no_dispersion(plan):
    for stage in plan.workflow_spec.stages:
        assert Modifier.DISPERSION not in stage.modifiers
        assert "dispersion" not in stage.options
    incar = _final_incar(plan)
    assert incar.get("IVDW") in (None, 0)
    record = plan.submission_spec["flow_spec"]["automatic_treatments"]
    assert all(t["modifier"] != Modifier.DISPERSION.value for t in record["applied_treatments"])
    assert record["recipe_policy"]["dispersion"]["applied"] is False
    return record["recipe_policy"]


# --- registry -------------------------------------------------------------------


def test_recipe_is_a_hidden_single_static_desired_output():
    workflow = desired_output_workflow_spec(RECIPE)
    assert workflow is not None and workflow.recipe == RECIPE
    assert [stage.stage_type.value for stage in workflow.stages] == ["static"]
    assert RECIPE in BROWSER_HIDDEN_DESIRED_OUTPUTS
    assert RECIPE not in {option["value"] for option in _desired_output_options()}
    # r2SCAN spec PR 5: the recipe's stage is the r2SCAN standard static, the same
    # shape as energy_only, so shape alone names energy_only (as in v1.11.0, when
    # both were PBE statics; PR 4: this recipe). The recipe is named by its
    # ``recipe`` field.
    assert workflow.stages == desired_output_workflow_spec("energy_only").stages
    assert desired_output_from_workflow_spec(workflow) == "energy_only"
    assert desired_output_from_workflow_spec(desired_output_workflow_spec("energy_only")) == "energy_only"


# --- spin ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, structure",
    [
        ("Cu", _fcc("Cu", 3.61)),
        ("Au", _fcc("Au", 4.08)),
        ("PbTe", _pbte()),
        ("Ir", _fcc("Ir", 3.84)),
        ("MgO", _rocksalt()),
        ("O2 solid", _molecular_o2()),
    ],
)
def test_every_phase_diagram_static_is_spin_polarised(name, structure):
    plan = _plan(structure)
    assert all(Modifier.SPIN_POLARIZED in stage.modifiers for stage in plan.workflow_spec.stages)
    incar = _final_incar(plan)
    if Modifier.SOC in plan.workflow_spec.stages[-1].modifiers:
        # vasp_ncl: no ISPIN; spin polarisation is the non-zero vector moments.
        assert incar.get("LNONCOLLINEAR") is True and "ISPIN" not in incar
        assert any(abs(component) > 0 for moment in incar["MAGMOM"] for component in moment)
    else:
        assert int(incar["ISPIN"]) == 2
    policy = plan.submission_spec["flow_spec"]["automatic_treatments"]["recipe_policy"]
    assert policy["spin"]["consideration_ids"] == [default_treatments.SPIN_CONSIDERATION_ID]
    assert policy["policy_id"] == phase_diagram_recipe.POLICY_ID
    assert policy["policy_version"] == phase_diagram_recipe.POLICY_VERSION


@pytest.mark.parametrize("name, structure", [("Au", _fcc("Au", 4.08)), ("PbTe", _pbte())])
def test_soc_statics_outside_the_spin_screen_start_from_magnetic_moments(name, structure):
    """Lee, 19 Dec 2026: pymatgen-initialised default moments everywhere, SOC included.

    Outside the element spin screen BMD's always-on spin rule still makes the
    SOC static Spin Polarised, so it starts from the non-zero pymatgen/MP vector
    moments and may relax to zero within VASP.
    """

    assert not structure_triggers_spin_screen(structure)
    plan = _plan(structure)
    stage = plan.workflow_spec.stages[-1]
    assert {Modifier.SOC, Modifier.SPIN_POLARIZED} <= stage.modifiers
    incar = _final_incar(plan)
    assert incar.get("LNONCOLLINEAR") is True and "ISPIN" not in incar
    assert any(abs(component) > 0 for moment in incar["MAGMOM"] for component in moment)
    record = plan.submission_spec["flow_spec"]["automatic_treatments"]
    spin_ids = [t["consideration_id"] for t in record["applied_treatments"] if t["modifier"] == Modifier.SPIN_POLARIZED.value]
    assert spin_ids == [default_treatments.SPIN_CONSIDERATION_ID]
    planning.check_plan(plan)


def test_spin_comes_from_the_bmd_wide_rule_and_matches_energy_only():
    """The recipe applies no spin of its own: the static equals energy_only's spin."""

    for structure in (_fcc("Cu", 3.61), _pbte()):
        plan = _plan(structure)
        treatments = plan.submission_spec["flow_spec"]["automatic_treatments"]["applied_treatments"]
        spin = [t for t in treatments if t["modifier"] == Modifier.SPIN_POLARIZED.value]
        assert [t["consideration_id"] for t in spin] == [default_treatments.SPIN_CONSIDERATION_ID]
        ordinary = _plan(structure, "energy_only")
        assert plan.workflow_spec.stages[-1].modifiers == ordinary.workflow_spec.stages[-1].modifiers
        recipe_incar, ordinary_incar = _final_incar(plan), _final_incar(ordinary)
        for key in ("ISPIN", "MAGMOM", "LNONCOLLINEAR", "LSORBIT"):
            assert recipe_incar.get(key) == ordinary_incar.get(key), key


def test_a_stage_that_is_not_spin_polarised_is_refused():
    from backend.calculations.models import StageSpec, StageType, Theory

    stage = StageSpec(stage_type=StageType.STATIC, theory=Theory.PBE, modifiers=frozenset())
    with pytest.raises(CalculationValidationError) as raised:
        phase_diagram_recipe.require_spin_polarised([stage])
    assert raised.value.diagnostic["code"] == phase_diagram_recipe.SPIN_REFUSED_CODE


def test_phase_diagram_static_follows_mp24s_kspacing():
    """r2SCAN spec section 5: MP24's k-points, KSPACING with no KPOINTS file
    (policy 1: the ``bmd_compute.static_kpoints/1`` KPOINTS file)."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        input_set = plan_stage_previews(_plan(_fcc("Cu", 3.61)))[-1]["input_set"]
    assert input_set.kpoints is None
    assert float(input_set.incar["KSPACING"]) == pytest.approx(planning.REQUIRED_KSPACING)
    assert str(input_set.incar["METAGGA"]).upper() == "R2SCAN"


# --- no dispersion ----------------------------------------------------------------


LOW_DIMENSIONAL = [("0D molecular O2", _molecular_o2, 0), ("1D chain", _chain, 1), ("2D graphite", _graphite, 2)]


@pytest.mark.parametrize("name, build, dimension", LOW_DIMENSIONAL)
def test_low_dimensional_phases_get_no_dispersion(name, build, dimension):
    structure = build()
    # Toy cells can read as another dimensionality: check, do not assume.
    observed = _dimensionality(structure)
    assert observed.get("dimensionality") == dimension, observed
    _assert_no_dispersion(_plan(structure))


def test_the_2d_trigger_is_removed_and_recorded():
    ordinary = _no_ordinary_plan_takes_d3(_graphite())
    # v2.0.0: IVDW = 12 on the first PBE relaxation of Phonons.
    assert "IVDW" not in _stage_incar(ordinary, 0)
    policy = _assert_no_dispersion(_plan(_graphite()))
    assert policy["dispersion"]["removed_triggers"] == [TWO_D]
    # Policy 2: nothing is stripped and the field is no longer written
    # (policy 1: "removed_from_stages" [1], the PBE static).
    assert "removed_from_stages" not in policy["dispersion"]
    record = _plan(_graphite()).submission_spec["flow_spec"]["automatic_treatments"]
    assert TWO_D not in record["advisory_consideration_ids"]
    assert any(item["consideration_id"] == TWO_D for item in record["not_applicable_considerations"])


@pytest.fixture
def forced_triggers(monkeypatch):
    """Every dispersion trigger fires for every structure (2D rule + #101's 0D rule)."""

    original = default_treatments._method_consideration_payload

    def payload(structure, *, workflow):
        result = dict(original(structure, workflow=workflow))
        ids = {c.get("id") for c in result.get("considerations", ())}
        extra = [{"id": cid} for cid in (TWO_D, ZERO_D) if cid not in ids]
        result["considerations"] = [*result.get("considerations", ()), *extra]
        return result

    monkeypatch.setattr(default_treatments, "_method_consideration_payload", payload)


@pytest.mark.parametrize(
    "name, build",
    [("0D molecular O2", _molecular_o2), ("1D chain", _chain), ("2D graphite", _graphite), ("3D Cu", lambda: _fcc("Cu", 3.61))],
)
def test_no_dispersion_even_when_every_trigger_fires(forced_triggers, name, build):
    # The forced triggers add D3 to no ordinary workflow (v2.0.0: they did, to
    # Phonons), and the phase-diagram static records both triggers.
    _no_ordinary_plan_takes_d3(build())
    policy = _assert_no_dispersion(_plan(build()))
    assert set(policy["dispersion"]["removed_triggers"]) == {TWO_D, ZERO_D}


def test_the_zero_dimensional_trigger_is_removed_and_recorded():
    """#101 (now on main) adds D3 for 0D structures under its own consideration ID."""

    ordinary = _no_ordinary_plan_takes_d3(_molecular_o2())
    # v2.0.0: Phonons applied ZERO_D's D3; now it is an advisory (the limitation).
    record = ordinary.submission_spec["flow_spec"]["automatic_treatments"]
    assert ZERO_D not in [t["consideration_id"] for t in record["applied_treatments"]]
    assert ZERO_D in record["advisory_consideration_ids"]
    policy = _assert_no_dispersion(_plan(_molecular_o2()))
    assert policy["dispersion"]["removed_triggers"] == [ZERO_D]
    # Policy 2: nothing to strip, the field is not written (policy 1: [1]).
    assert "removed_from_stages" not in policy["dispersion"]


def test_a_dispersion_setting_that_survives_is_refused():
    # Policy 2: no BMD rule gives a stage D3 (from v3.0.0 none at all), so the
    # guard is checked on a stage that carries it (v2.0.0 forced the automatic
    # D3 rule onto every stage; policy 1 forced a failed strip).
    from backend.calculations.dispersion import dispersion_option_payload
    from backend.calculations.models import StageSpec, StageType, Theory

    stage = StageSpec(StageType.STATIC, Theory.R2SCAN, {Modifier.DISPERSION}, options=dispersion_option_payload("dftd3-bj"))
    with pytest.raises(CalculationValidationError) as info:
        phase_diagram_recipe.require_no_dispersion([stage])
    assert info.value.diagnostic["code"] == phase_diagram_recipe.DISPERSION_REFUSED_CODE
    assert info.value.diagnostic["stage_indices"] == [1]


R2SCAN_STANDARD_OUTPUTS = ("energy_only", "relaxed_structure", "relaxed_energy", RECIPE)


@pytest.mark.parametrize("output", R2SCAN_STANDARD_OUTPUTS)
@pytest.mark.parametrize(
    "name, build",
    [("0D molecular O2", _molecular_o2), ("1D chain", _chain), ("2D graphite", _graphite), ("3D Cu", lambda: _fcc("Cu", 3.61))],
)
def test_no_r2scan_standard_or_phase_diagram_stage_ever_carries_d3(forced_triggers, name, build, output):
    """Replaces the policy-1 strip (removed in r2SCAN spec PR 5) as the guard.

    With every dispersion trigger forced on, no stage of the phase-diagram static
    or of any r2SCAN standard plan carries D3: no Dispersion modifier, no
    dispersion option and no IVDW in any generated INCAR.
    """

    plan = _plan(build(), output)
    for index, stage in enumerate(plan.workflow_spec.stages):
        assert not phase_diagram_recipe.stage_has_dispersion(stage), (output, index)
        assert _stage_incar(plan, index).get("IVDW") in (None, 0), (output, index)
    applied = plan.submission_spec["flow_spec"]["automatic_treatments"]["applied_treatments"]
    assert all(t["modifier"] != Modifier.DISPERSION.value for t in applied)


def test_a_custom_r2scan_standard_plan_never_carries_d3(forced_triggers):
    # Posted unmarked, as the browser posts it: r2scan_standard.implicit_job names the jobs.
    custom = {"stages": [
        {"stage_type": stage_type, "theory": theory, "modifiers": [], "options": {}}
        for stage_type, theory in (("relax", "pbesol"), ("relax", "r2scan"), ("static", "r2scan"))
    ]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = main.plan_calculation_request(
            structure_text=Poscar(_graphite()).get_str(), fmt="poscar", custom_workflow=custom
        )
    assert [stage.theory.value for stage in plan.workflow_spec.stages] == ["pbesol", "r2scan", "r2scan"]
    for index, stage in enumerate(plan.workflow_spec.stages):
        assert not phase_diagram_recipe.stage_has_dispersion(stage), index
        assert _stage_incar(plan, index).get("IVDW") in (None, 0), index


# --- ordinary plans unchanged -------------------------------------------------------


def test_ordinary_plans_carry_no_recipe_policy():
    plan = _plan(_graphite(), "relaxed_energy")
    assert "recipe_policy" not in plan.submission_spec["flow_spec"]["automatic_treatments"]
