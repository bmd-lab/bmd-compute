"""Spin polarisation always on (method considerations policy v8).

Every structure in a BMD-managed Desired Output runs spin-polarised from the
pymatgen/Materials Project ferromagnetic starting moments, as the Materials
Project does. The former element screen (SPIN_TRIGGER_CLASSES) is evidence on
the consideration; it still decides two things, each tested here:

- phonon workflows stay non-magnetic, and refuse structures in the screen;
- structure searches stay at ISPIN = 1 and refuse screen elements.

Automatic SOC stages are Spin Polarised too, so they start from the
pymatgen/Materials Project moments for every structure (lab decision, Dec
2026). Custom workflows are not changed.
"""

from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

import main
from backend.calculations.default_treatments import (
    AUTOMATIC_APPLICATION_NOT_APPLICABLE,
    PHONONS_EXCLUDED_TREATMENT_CODE,
    SOC_CONSIDERATION_ID,
    SPIN_COMPOSITION_SCREEN_CONSIDERATION_ID,
    SPIN_CONSIDERATION_ID,
    SPIN_PHONONS_NOT_APPLIED_CODE,
    SPIN_PHONONS_NOT_APPLIED_REASON,
    automatic_default_treatment_policy,
    resolve_default_treatments,
)
from backend.calculations.method_considerations import (
    POLICY_VERSION,
    SPIN_ALWAYS_ON_CONSIDERATION_ID,
    SPIN_COMPOSITION_CONSIDERATION_ID,
    method_consideration_payload,
)
from backend.calculations.models import Modifier, StageSpec, StageType, Theory, WorkflowSpec
from backend.calculations.registry import (
    CalculationValidationError,
    desired_output_workflow_spec,
)
from backend.generated_inputs import preview_generated_inputs
from backend.phonons.workflow import PHONON_FORCE_AUTO_ISPIN, PHONON_FORCE_BMD_INCAR_AMENDMENTS
from backend.structure_search.admission import require_admissible_search
from backend.structure_search.incar_policy import incar_ladder, search_cutoff_record, search_wide_settings
from backend.structure_search.spec import StructureSearchSpec


def fcc_primitive(symbols, a, coords):
    lattice = Lattice([[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]])
    return Structure(lattice, symbols, coords)


def silicon():
    return fcc_primitive(["Si", "Si"], 5.43, [[0, 0, 0], [0.25, 0.25, 0.25]])


def copper():
    return fcc_primitive(["Cu"], 3.615, [[0, 0, 0]])


def rocksalt_nacl():
    return fcc_primitive(["Na", "Cl"], 5.64, [[0, 0, 0], [0.5, 0.5, 0.5]])


def rocksalt_pbte():
    # Pb is in the SOC screen but not in the spin screen.
    return fcc_primitive(["Pb", "Te"], 6.46, [[0, 0, 0], [0.5, 0.5, 0.5]])


def bcc_iron():
    return Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def fcc_iridium():
    # Ir is in both the spin screen (5d) and the SOC screen.
    return fcc_primitive(["Ir"], 3.84, [[0, 0, 0]])


def alpha_oxygen():
    # Model O2 molecular solid (1.21 A bond, 3.5 A cell): outside the spin
    # screen, so it ran unpolarised before policy v8 and is spin-polarised now.
    lattice = Lattice.orthorhombic(3.5, 3.5, 4.0)
    return Structure(
        lattice,
        ["O", "O"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.21]],
        coords_are_cartesian=True,
    )


def _resolve(structure, desired_output):
    return resolve_default_treatments(
        structure,
        desired_output_workflow_spec(desired_output),
        desired_output=desired_output,
    )


def _modifiers(workflow):
    return [
        (stage.stage_type.value, stage.theory.value, sorted(m.value for m in stage.modifiers))
        for stage in workflow.stages
    ]


def _incar_lines(structure, workflow, *prefixes):
    preview = preview_generated_inputs(structure, workflow, resources={"ntasks": 24})
    return [line for line in preview["incar"].splitlines() if line.startswith(prefixes)]


# --------------------------------------------------------------------------
# The consideration
# --------------------------------------------------------------------------


def test_policy_version_is_10():
    # Policy 10 (PBEsol base) and 9 (r2SCAN switch) keep always-on spin unchanged
    # (v2.0.0: policy 9; v1.11.0: policy 8).
    assert POLICY_VERSION == 10
    assert SPIN_ALWAYS_ON_CONSIDERATION_ID == SPIN_CONSIDERATION_ID == "spin.always_on"
    # The v1-v7 ID is kept so earlier records stay readable.
    assert SPIN_COMPOSITION_CONSIDERATION_ID == SPIN_COMPOSITION_SCREEN_CONSIDERATION_ID
    assert SPIN_COMPOSITION_CONSIDERATION_ID == "spin.composition_screen"


@pytest.mark.parametrize(
    ("factory", "screen_elements"),
    [
        (silicon, []),
        (copper, []),
        (rocksalt_nacl, []),
        (alpha_oxygen, []),
        (rocksalt_pbte, []),
        (bcc_iron, ["Fe"]),
        (fcc_iridium, ["Ir"]),
    ],
)
def test_every_structure_raises_always_on_spin_with_screen_as_evidence(factory, screen_elements):
    payload = method_consideration_payload(factory())
    ids = [item["id"] for item in payload["considerations"]]

    assert ids.count(SPIN_ALWAYS_ON_CONSIDERATION_ID) == 1
    assert SPIN_COMPOSITION_CONSIDERATION_ID not in ids
    spin = next(
        item for item in payload["considerations"] if item["id"] == SPIN_ALWAYS_ON_CONSIDERATION_ID
    )
    assert spin["trigger_classes"] == ["always_on"]
    assert spin["observed_evidence"]["rule"] == "always_on"
    assert spin["observed_evidence"]["spin_screen_elements"] == screen_elements
    # policies 9 and 10: version bumps only, the always-on rule is unchanged
    # (v2.0.0: 9; v1.11.0: 8).
    assert spin["policy_source"]["policy_version"] == 10


def test_spin_consideration_cites_materials_project_pymatgen_and_horton():
    payload = method_consideration_payload(silicon())
    spin = payload["considerations"][0]
    references = spin["policy_source"]["references"]

    assert references[0]["url"] == (
        "https://docs.materialsproject.org/methodology/"
        "materials-methodology/calculation-details"
    )
    assert "MPRelaxSet" in references[1]["citation"]
    assert references[2]["doi"] == "10.1038/s41524-019-0199-7"
    assert "Horton" in references[2]["citation"]
    limitations = " ".join(spin["limitations"])
    assert "antiferromagnetic" in limitations
    assert "spurious moment" in limitations
    assert "policy version 8" in limitations


# --------------------------------------------------------------------------
# Desired Outputs
# --------------------------------------------------------------------------


@pytest.mark.parametrize("factory", [silicon, copper, rocksalt_nacl, alpha_oxygen, bcc_iron])
@pytest.mark.parametrize(
    "desired_output",
    ["energy_only", "relaxed_structure", "relaxed_energy", "electronic_dos", "electronic_band_structure"],
)
def test_every_desired_output_stage_is_spin_polarised_including_hse06(factory, desired_output):
    result = _resolve(factory(), desired_output)

    assert all(
        Modifier.SPIN_POLARIZED in stage.modifiers for stage in result.resolved_workflow.stages
    )
    spin = next(
        treatment
        for treatment in result.applied_treatments
        if treatment.consideration_id == SPIN_CONSIDERATION_ID
    )
    assert spin.stage_indices == tuple(range(1, len(result.resolved_workflow.stages) + 1))


def test_hse06_stages_receive_spin():
    stages = _resolve(silicon(), "electronic_dos").resolved_workflow.stages

    hse06 = [stage for stage in stages if stage.theory is Theory.HSE06]
    assert len(hse06) == 2
    assert all(Modifier.SPIN_POLARIZED in stage.modifiers for stage in hse06)


def test_generated_incar_is_spin_polarised_from_materials_project_moments():
    si = silicon()
    assert _incar_lines(si, _resolve(si, "energy_only").resolved_workflow, "ISPIN", "MAGMOM") == [
        "ISPIN = 2",
        "MAGMOM = 2*0.6",
    ]
    fe = bcc_iron()
    assert _incar_lines(fe, _resolve(fe, "energy_only").resolved_workflow, "ISPIN", "MAGMOM") == [
        "ISPIN = 2",
        "MAGMOM = 2*5.0",
    ]


# --------------------------------------------------------------------------
# SOC stages start from the pymatgen/Materials Project moments everywhere
# --------------------------------------------------------------------------


def _vector_magmom(line):
    values = [float(value) for value in line.removeprefix("MAGMOM = ").split()]
    return [values[index:index + 3] for index in range(0, len(values), 3)]


def test_soc_stage_outside_spin_screen_is_spin_polarised_and_starts_from_default_moments():
    pbte = rocksalt_pbte()
    result = _resolve(pbte, "energy_only")

    # BMD standard 3: energy_only is the r2SCAN static (v1.11.0: PBE).
    assert _modifiers(result.resolved_workflow) == [("static", "r2scan", ["soc", "spin_polarized"])]
    spin = next(
        treatment
        for treatment in result.applied_treatments
        if treatment.consideration_id == SPIN_CONSIDERATION_ID
    )
    assert spin.stage_indices == (1,)
    lines = _incar_lines(pbte, result.resolved_workflow, "MAGMOM", "LSORBIT")
    assert lines[0] == "LSORBIT = True"
    # 0.6 uB (pymatgen's default for unlisted elements) along SAXIS = z.
    assert _vector_magmom(lines[1]) == [[0.0, 0.0, 0.6], [0.0, 0.0, 0.6]]


def test_relaxed_energy_soc_static_is_spin_polarised_for_every_structure():
    result = _resolve(rocksalt_pbte(), "relaxed_energy")

    # BMD standard 3: PBEsol pre-relax, r2SCAN relax, r2SCAN static (v1.11.0:
    # PBE relax, PBE relax, PBE static); spin on all, SOC on the static only.
    assert _modifiers(result.resolved_workflow) == [
        ("relax", "pbesol", ["spin_polarized"]),
        ("relax", "r2scan", ["spin_polarized"]),
        ("static", "r2scan", ["soc", "spin_polarized"]),
    ]
    spin = next(
        treatment
        for treatment in result.applied_treatments
        if treatment.consideration_id == SPIN_CONSIDERATION_ID
    )
    assert spin.stage_indices == (1, 2, 3)


def test_soc_stage_inside_spin_screen_keeps_spin_and_magnetic_moments():
    ir = fcc_iridium()
    result = _resolve(ir, "energy_only")

    # BMD standard 3: energy_only is the r2SCAN static (v1.11.0: PBE).
    assert _modifiers(result.resolved_workflow) == [("static", "r2scan", ["soc", "spin_polarized"])]
    magmom = _incar_lines(ir, result.resolved_workflow, "MAGMOM")
    assert magmom and any(any(component for component in vector) for vector in _vector_magmom(magmom[0]))


def test_custom_soc_stage_outside_spin_screen_still_starts_from_zero():
    pbte = rocksalt_pbte()
    custom = WorkflowSpec([StageSpec(StageType.STATIC, Theory.PBE, {Modifier.SOC})], recipe="custom")

    lines = _incar_lines(pbte, custom, "MAGMOM")
    assert _vector_magmom(lines[0]) == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def test_hse06_stages_outside_spin_screen_keep_spin_when_soc_is_omitted():
    result = _resolve(rocksalt_pbte(), "electronic_dos")

    assert all(
        Modifier.SPIN_POLARIZED in stage.modifiers for stage in result.resolved_workflow.stages
    )
    assert [item["consideration_id"] for item in result.omitted_treatments] == [SOC_CONSIDERATION_ID]


# --------------------------------------------------------------------------
# Phonons stay non-magnetic
# --------------------------------------------------------------------------


@pytest.mark.parametrize("factory", [silicon, copper, rocksalt_nacl])
def test_phonons_outside_spin_screen_run_non_magnetic_with_recorded_not_applied(factory):
    result = _resolve(factory(), "phonons")

    assert all(
        Modifier.SPIN_POLARIZED not in stage.modifiers for stage in result.resolved_workflow.stages
    )
    assert SPIN_CONSIDERATION_ID not in [
        treatment.consideration_id for treatment in result.applied_treatments
    ]
    assert {
        "code": SPIN_PHONONS_NOT_APPLIED_CODE,
        "consideration_id": SPIN_CONSIDERATION_ID,
        "modifier": "spin_polarized",
        "reason": SPIN_PHONONS_NOT_APPLIED_REASON,
    } in [dict(item) for item in result.not_applicable_considerations]
    assert SPIN_PHONONS_NOT_APPLIED_REASON.startswith("Not applied: phonons are non-magnetic.")
    # The force stage itself is pinned non-magnetic.
    assert PHONON_FORCE_BMD_INCAR_AMENDMENTS["ISPIN"] == 1
    assert PHONON_FORCE_AUTO_ISPIN is False


@pytest.mark.parametrize("factory", [bcc_iron, fcc_iridium])
def test_phonons_refuse_structures_in_the_spin_screen(factory):
    with pytest.raises(CalculationValidationError) as excinfo:
        _resolve(factory(), "phonons")

    assert excinfo.value.diagnostic["code"] == PHONONS_EXCLUDED_TREATMENT_CODE
    assert "Spin Polarised" in excinfo.value.diagnostic["triggered_treatments"]


def test_phonons_still_refuse_soc_structures_outside_the_spin_screen():
    with pytest.raises(CalculationValidationError) as excinfo:
        _resolve(rocksalt_pbte(), "phonons")

    assert excinfo.value.diagnostic["triggered_treatments"] == ["Spin-Orbit Coupling (SOC)"]


# --------------------------------------------------------------------------
# Structure search stays non-magnetic
# --------------------------------------------------------------------------


def _search_spec(elements, counts):
    return StructureSearchSpec(
        elements=elements,
        counts=counts,
        min_atoms=sum(counts),
        max_atoms=4 * sum(counts),
        num_generations=10,
        stop_criterion=5,
        kresol_start=(0.12, 0.10, 0.08, 0.04, 0.02),
        walltime="24:00:00",
    )


def test_structure_searches_are_spin_polarised_on_every_step():
    """Every search step is spin-polarised (INCAR policy 6, the MP24 standard).

    Up to v1.11.0 (feb3628, admission v4) searches kept the element-screen
    spin (lab decision, Dec 2026): ``ISPIN = 1`` on every step outside the
    screen. INCAR policy 6 runs MP24's jobs, which are spin-polarised, and
    sets ``ISPIN = 2`` on steps 1-2 too, with MP24's start moments written
    per candidate.
    """

    for step in range(1, 6):
        assert search_wide_settings(step)["ISPIN"] == 2
    require_admissible_search(_search_spec(("Si", "O"), (1, 2)))
    require_admissible_search(_search_spec(("Fe", "O"), (2, 3)))
    assert {step.settings["ISPIN"] for step in incar_ladder(search_cutoff_record(("Si", "O")), counts=(1, 2))} == {2}
    assert {step.settings["ISPIN"] for step in incar_ladder(search_cutoff_record(("Fe", "O")), counts=(2, 3))} == {2}


# --------------------------------------------------------------------------
# Custom workflows, policy record and panel wording
# --------------------------------------------------------------------------


def test_custom_workflow_is_not_made_spin_polarised():
    si = silicon()
    custom = WorkflowSpec([StageSpec(StageType.STATIC, Theory.PBE)], recipe="custom")

    assert _incar_lines(si, custom, "ISPIN", "MAGMOM") == ["ISPIN = 1"]


def test_policy_record_describes_always_on_spin_and_its_carve_outs():
    policy = automatic_default_treatment_policy()
    spin = policy["treatments"][0]

    assert spin["consideration_id"] == SPIN_CONSIDERATION_ID
    assert spin["trigger"] == "always (every structure), as in the Materials Project"
    assert spin["incar_effect"] == {"ISPIN": 2}
    assert "0.6 uB" in spin["initial_magnetic_moments"]
    assert spin["phonon_workflows"] == SPIN_PHONONS_NOT_APPLIED_REASON
    assert spin["replaces"] == SPIN_COMPOSITION_SCREEN_CONSIDERATION_ID
    assert policy["phonon_workflows"]["excluded_treatments"][0] == "spin_polarized"


def test_panel_wording_for_applied_and_phonon_not_applied_spin():
    applied = {
        "id": SPIN_ALWAYS_ON_CONSIDERATION_ID,
        "automatic_application_state": "applied",
        "display_name": "Spin Polarisation",
    }
    assert main._method_consideration_browser_name(applied) == "Spin Polarisation applied"
    summary = main._method_consideration_browser_summary(applied)
    assert summary.startswith(
        "BMD Compute runs every structure spin-polarised, as the Materials Project does"
    )
    assert "ferromagnetic" in summary

    phonons = {
        "id": SPIN_ALWAYS_ON_CONSIDERATION_ID,
        "automatic_application_state": AUTOMATIC_APPLICATION_NOT_APPLICABLE,
        "automatic_not_applicable": {"reason": SPIN_PHONONS_NOT_APPLIED_REASON},
        "display_name": "Spin Polarisation",
    }
    assert main._method_consideration_browser_name(phonons) == "Spin Polarisation not applied"
    assert main._method_consideration_browser_summary(phonons) == SPIN_PHONONS_NOT_APPLIED_REASON

    # Records made under policy v1-v7 still render.
    legacy = {
        "id": SPIN_COMPOSITION_CONSIDERATION_ID,
        "automatic_application_state": "applied",
        "trigger_elements": ["Fe"],
        "display_name": "Spin Polarisation",
    }
    assert main._method_consideration_browser_name(legacy) == "Spin Polarisation applied"
    assert main._method_consideration_browser_summary(legacy).startswith(
        "Fe detected. Spin Polarisation has been included automatically"
    )
