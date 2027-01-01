"""Automatic DFT-D3(BJ) for molecular solids (0D) as well as layered (2D) structures.

Method considerations policy v7. Detection is unchanged: pymatgen CrystalNN bonds
(Pan et al., Inorg. Chem. 60, 1590 (2021)) and Larsen dimensionality (Larsen et
al., Phys. Rev. Materials 3, 034003 (2019)). The structures are models built from
literature lattice parameters; they test the classification, not the geometry.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from pymatgen.core import Lattice, Molecule, Structure

import main
from backend.calculations.default_treatments import (
    AUTOMATIC_APPLICATION_APPLIED,
    DISPERSION_CONSIDERATION_ID,
    DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID,
    resolve_default_treatments,
)
from backend.calculations.method_considerations import (
    DISPERSION_TWO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID,
    DISPERSION_ZERO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID,
    POLICY_VERSION,
    method_considerations_for_structure,
)
from backend.calculations.models import Modifier, StageType, Theory
from backend.calculations.registry import desired_output_workflow_spec
from backend.generated_inputs import preview_generated_inputs
from backend.structure_dimensionality import observe_structure_dimensionality
from conftest import planned


# --- model structures -------------------------------------------------------

def _pa3_linear_molecules(a, end, bond, centre=None):
    """Pa-3 fcc of linear molecules along <111> (alpha-N2, CO2 type)."""

    centres = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
    axes = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    species, coords = [], []
    for centre_frac, axis in zip(centres, axes):
        unit = np.array(axis) / math.sqrt(3)
        middle = np.array(centre_frac) * a
        if centre is None:
            species += [end, end]
            coords += [middle + unit * bond / 2, middle - unit * bond / 2]
        else:
            species += [centre, end, end]
            coords += [middle, middle + unit * bond, middle - unit * bond]
    return Structure(Lattice.cubic(a), species, coords, coords_are_cartesian=True)


def _c2m_diatomics(element, a, b, c, beta, bond):
    """C2/m, molecules at (0,0,0) and (1/2,1/2,0) normal to ab (alpha-O2 type)."""

    lattice = Lattice.monoclinic(a, b, c, beta)
    normal = np.cross(lattice.matrix[0], lattice.matrix[1])
    normal /= np.linalg.norm(normal)
    species, coords = [], []
    for frac in [(0, 0, 0), (0.5, 0.5, 0)]:
        middle = lattice.get_cartesian_coords(frac)
        species += [element, element]
        coords += [middle + normal * bond / 2, middle - normal * bond / 2]
    return Structure(lattice, species, coords, coords_are_cartesian=True)


def _cmce(element, a, b, c, y, z):
    return Structure.from_spacegroup(
        "Cmce", Lattice.orthorhombic(a, b, c), [element], [[0, y, z]]
    )


def alpha_o2():
    return _c2m_diatomics("O", 5.403, 3.429, 5.086, 132.53, 1.207)


def alpha_n2():
    return _pa3_linear_molecules(5.661, "N", 1.098)


def solid_h2():
    lattice = Lattice.hexagonal(3.78, 6.16)
    species, coords = [], []
    for frac in [(1 / 3, 2 / 3, 0.25), (2 / 3, 1 / 3, 0.75)]:
        middle = lattice.get_cartesian_coords(frac)
        species += ["H", "H"]
        coords += [middle + [0, 0, 0.37], middle - [0, 0, 0.37]]
    return Structure(lattice, species, coords, coords_are_cartesian=True)


def alpha_f2():
    return _c2m_diatomics("F", 5.50, 3.28, 7.28, 102.17, 1.42)


def solid_cl2():
    return _cmce("Cl", 6.24, 4.48, 8.26, 0.1017, 0.0806)


def solid_i2():
    return _cmce("I", 7.18, 4.71, 9.81, 0.1543, 0.1174)


def dry_ice_co2():
    return _pa3_linear_molecules(5.624, "O", 1.16, centre="C")


def urea():
    return Structure.from_spacegroup(
        113,
        Lattice.tetragonal(5.565, 4.684),
        ["C", "O", "N", "H", "H"],
        [
            [0, 0.5, 0.3260],
            [0, 0.5, 0.5953],
            [0.1459, 0.6459, 0.1766],
            [0.2575, 0.7575, 0.2827],
            [0.1441, 0.6441, -0.0380],
        ],
    )


def o2_in_a_box():
    return Molecule(["O", "O"], [[0, 0, 0], [0, 0, 1.21]]).get_boxed_structure(12, 12, 12)


def solid_argon():
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.26), ["Ar"], [[0, 0, 0]])


def ammonium_chloride():
    h = 1.03 / math.sqrt(3) / 3.87
    return Structure(
        Lattice.cubic(3.87),
        ["N", "Cl", "H", "H", "H", "H"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [h, h, h], [-h, -h, h], [-h, h, -h], [h, -h, -h]],
    )


def graphite():
    return Structure.from_spacegroup(
        194, Lattice.hexagonal(2.464, 6.711), ["C", "C"], [[0, 0, 0.25], [1 / 3, 2 / 3, 0.25]]
    )


def mos2():
    return Structure.from_spacegroup(
        194, Lattice.hexagonal(3.16, 12.29), ["Mo", "S"], [[1 / 3, 2 / 3, 0.25], [1 / 3, 2 / 3, 0.621]]
    )


def trigonal_se():
    return Structure.from_spacegroup(152, Lattice.hexagonal(4.366, 4.954), ["Se"], [[0.2254, 0, 1 / 3]])


def silicon():
    return Structure.from_spacegroup("Fd-3m", Lattice.cubic(5.431), ["Si"], [[0, 0, 0]])


def rocksalt_nacl():
    return Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )


def rocksalt_mgo():
    return Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(4.212), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )


def corundum():
    return Structure.from_spacegroup(
        167, Lattice.hexagonal(4.759, 12.991), ["Al", "O"], [[0, 0, 0.35216], [0.30624, 0, 0.25]]
    )


def alpha_quartz():
    return Structure.from_spacegroup(
        154, Lattice.hexagonal(4.913, 5.405), ["Si", "O"], [[0.4697, 0, 2 / 3], [0.4135, 0.2669, 0.7857]]
    )


def fcc_copper():
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(3.615), ["Cu"], [[0, 0, 0]])


def fcc_gold():
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.078), ["Au"], [[0, 0, 0]])


def bcc_iron():
    return Structure.from_spacegroup("Im-3m", Lattice.cubic(2.866), ["Fe"], [[0, 0, 0]])


MOLECULAR_SOLIDS = [alpha_o2, alpha_n2, solid_h2, alpha_f2, solid_cl2, solid_i2, dry_ice_co2, urea]
# Zero-dimensional by the published bonding method; documented as known limitations.
ZERO_DIMENSIONAL_EDGE_CASES = [o2_in_a_box, solid_argon, ammonium_chloride]
LAYERED = [graphite, mos2]
THREE_DIMENSIONAL = [
    silicon, rocksalt_nacl, rocksalt_mgo, corundum, alpha_quartz, fcc_copper, fcc_gold, bcc_iron,
]


def _ids(factories):
    return [factory.__name__ for factory in factories]


def _dispersion_ids(structure):
    return [
        consideration.id
        for consideration in method_considerations_for_structure(structure)
        if consideration.method == "dispersion"
    ]


# --- classification ---------------------------------------------------------

@pytest.mark.parametrize(
    ("factory", "expected"),
    [(f, 0) for f in MOLECULAR_SOLIDS + ZERO_DIMENSIONAL_EDGE_CASES]
    + [(f, 2) for f in LAYERED]
    + [(trigonal_se, 1)]
    + [(f, 3) for f in THREE_DIMENSIONAL],
    ids=_ids(MOLECULAR_SOLIDS + ZERO_DIMENSIONAL_EDGE_CASES) + _ids(LAYERED)
    + ["trigonal_se"] + _ids(THREE_DIMENSIONAL),
)
def test_crystalnn_larsen_classification(factory, expected):
    observation = observe_structure_dimensionality(factory())

    assert observation.status == "observed"
    assert observation.dimensionality == expected


def test_molecular_components_are_whole_molecules():
    observation = observe_structure_dimensionality(alpha_n2())

    assert len(observation.components) == 4
    assert all(component.dimensionality == 0 for component in observation.components)
    assert all(len(component.site_ids) == 2 for component in observation.components)


# --- considerations ---------------------------------------------------------

def test_policy_version_is_10_and_keeps_the_v7_zero_dimensional_rule():
    # v7 added the 0D rule; v8 made spin always on; v9 (r2SCAN switch) limits
    # D3 to PBE relax/static stages; v10 (PBEsol base) applies D3 to no stage
    # (v2.0.0: policy 9; v1.11.0: policy 8).
    assert POLICY_VERSION == 10


@pytest.mark.parametrize(
    "factory", MOLECULAR_SOLIDS + ZERO_DIMENSIONAL_EDGE_CASES,
    ids=_ids(MOLECULAR_SOLIDS + ZERO_DIMENSIONAL_EDGE_CASES),
)
def test_zero_dimensional_structures_raise_only_the_zero_dimensional_dispersion(factory):
    assert _dispersion_ids(factory()) == [DISPERSION_ZERO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID]


@pytest.mark.parametrize("factory", LAYERED, ids=_ids(LAYERED))
def test_layered_structures_raise_only_the_unchanged_two_dimensional_dispersion(factory):
    assert _dispersion_ids(factory()) == [DISPERSION_TWO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID]


@pytest.mark.parametrize(
    "factory", THREE_DIMENSIONAL + [trigonal_se], ids=_ids(THREE_DIMENSIONAL) + ["trigonal_se"]
)
def test_three_and_one_dimensional_structures_raise_no_dispersion(factory):
    assert _dispersion_ids(factory()) == []


def test_zero_dimensional_consideration_records_trigger_references_and_limitations():
    (consideration,) = [
        item for item in method_considerations_for_structure(alpha_o2())
        if item.method == "dispersion"
    ]

    assert consideration.modifier == Modifier.DISPERSION.value
    assert consideration.trigger_classes == ("zero_dimensional_bonded_connectivity",)
    trigger = consideration.observed_evidence["triggers"][0]
    assert trigger["dimensionality"] == 0
    assert trigger["method"]["id"] == "pymatgen.crystalnn_larsen_dimensionality"
    assert "molecular solid" in consideration.reason
    assert "Consider enabling a dispersion correction" in consideration.reason
    # policies 9 and 10: version bumps, the 0D rule is unchanged (v2.0.0: 9;
    # v1.11.0: 8).
    assert consideration.policy_source["policy_version"] == 10
    assert consideration.policy_source["rule_id"] == (
        DISPERSION_ZERO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID
    )
    assert [reference["doi"] for reference in consideration.policy_source["references"]] == [
        "10.1021/acs.inorgchem.0c02996",
        "10.1103/PhysRevMaterials.3.034003",
        "10.1063/1.3382344",
        "10.1002/jcc.21759",
    ]
    limitations = " ".join(consideration.limitations)
    for documented in ("NH4Cl", "ice", "noble gases", "single molecule in a vacuum box"):
        assert documented in limitations


def test_two_dimensional_consideration_is_unchanged_apart_from_the_policy_version():
    (consideration,) = [
        item for item in method_considerations_for_structure(graphite())
        if item.method == "dispersion"
    ]

    assert consideration.trigger_classes == ("two_dimensional_bonded_connectivity",)
    assert consideration.reason.startswith(
        "This structure has two-dimensional bonded connectivity."
    )
    assert set(consideration.policy_source) == {
        "policy_id", "policy_version", "implementation", "authority", "rule_id",
    }
    assert len(consideration.limitations) == 1


# --- automatic D3 in BMD-managed Desired Outputs ----------------------------

# BMD standard 3: D3 is applied only to PBE relax/static stages, so the
# r2SCAN Relaxed Energy never takes it; the default is Phonons, whose two PBE
# relaxations still do (the electronic DOS until r2SCAN spec PR 7 put it on
# the r2SCAN geometry; v1.11.0: relaxed_energy).
def _resolve(structure, desired_output="phonons"):
    return resolve_default_treatments(
        structure,
        desired_output_workflow_spec(desired_output),
        desired_output=desired_output,
    )


def _pbe_d3_stages(workflow):
    return [
        stage
        for stage in workflow.stages
        if stage.theory is Theory.PBE
        and stage.stage_type in {StageType.RELAX, StageType.STATIC, StageType.PHONON_FORCES}
    ]


# BMD standard 3: the PBE relaxations of Phonons (the DOS and band structure
# outputs until r2SCAN spec PR 7, now without D3: test_hse06_outputs_take_no_d3;
# v1.11.0: relaxed_structure, relaxed_energy).
@pytest.mark.parametrize("desired_output", ["phonons"])
@pytest.mark.parametrize(
    ("factory", "consideration_id"),
    [(alpha_n2, DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID),
     (solid_cl2, DISPERSION_ZERO_DIMENSIONAL_CONSIDERATION_ID),
     (graphite, DISPERSION_CONSIDERATION_ID)],
    # MoS2 left in spec PR 7: Phonons refuse it (SOC), so no Desired Output
    # gives it D3; its 2D detection is still tested through LAYERED.
    ids=["alpha_n2", "solid_cl2", "graphite"],
)
def test_d3_is_applied_to_zero_and_two_dimensional_structures(factory, consideration_id, desired_output):
    result = _resolve(factory(), desired_output)

    dispersion = [
        treatment for treatment in result.applied_treatments
        if treatment.modifier is Modifier.DISPERSION
    ]
    assert [treatment.consideration_id for treatment in dispersion] == [consideration_id]
    stages = _pbe_d3_stages(result.resolved_workflow)
    assert stages
    for stage in stages:
        assert Modifier.DISPERSION in stage.modifiers
        assert stage.options["dispersion"] == {"method": "dftd3-bj"}


@pytest.mark.parametrize("desired_output", ["electronic_dos", "electronic_band_structure"])
@pytest.mark.parametrize("factory", [alpha_n2, graphite], ids=["alpha_n2", "graphite"])
def test_hse06_outputs_take_no_d3(factory, desired_output):
    # r2SCAN spec PR 7: the HSE06 outputs relax with the r2SCAN standard, which
    # has no dispersion correction (method considerations policy 9).
    result = _resolve(factory(), desired_output)
    assert all(Modifier.DISPERSION not in stage.modifiers for stage in result.resolved_workflow.stages)


@pytest.mark.parametrize(
    "factory", [silicon, rocksalt_nacl, fcc_copper, corundum, trigonal_se],
    ids=["silicon", "rocksalt_nacl", "fcc_copper", "corundum", "trigonal_se"],
)
def test_d3_is_not_applied_to_three_or_one_dimensional_structures(factory):
    result = _resolve(factory())

    assert all(
        treatment.modifier is not Modifier.DISPERSION
        for treatment in result.applied_treatments
    )
    assert all(
        Modifier.DISPERSION not in stage.modifiers
        for stage in result.resolved_workflow.stages
    )


def test_zero_dimensional_d3_reaches_the_generated_incar():
    structure = alpha_n2()
    # BMD standard 3: D3 reaches the PBE relaxations of Phonons (the electronic
    # DOS's until r2SCAN spec PR 7; v1.11.0: the energy_only PBE static).
    result = _resolve(structure, "phonons")

    preview = preview_generated_inputs(
        structure, planned(structure, result.resolved_workflow), resources={"ntasks": 24}
    )
    assert "IVDW = 12" in preview["incar"]

    silicon_structure = silicon()
    silicon_preview = preview_generated_inputs(
        silicon_structure,
        planned(silicon_structure, _resolve(silicon_structure, "phonons").resolved_workflow),
        resources={"ntasks": 24},
    )
    assert "IVDW" not in silicon_preview["incar"]


def test_zero_and_two_dimensional_d3_resolve_to_identical_stages():
    molecular = _resolve(alpha_n2()).resolved_workflow
    layered = _resolve(graphite()).resolved_workflow

    assert [(stage.stage_type, stage.theory, stage.modifiers, dict(stage.options)) for stage in molecular.stages] == [
        (stage.stage_type, stage.theory, stage.modifiers, dict(stage.options)) for stage in layered.stages
    ]


# --- Method Considerations panel wording ------------------------------------

def _applied(consideration_id):
    return {
        "id": consideration_id,
        "automatic_application_state": AUTOMATIC_APPLICATION_APPLIED,
        "automatic_application": None,
        "unsupported_omission": None,
    }


def test_panel_wording_names_molecular_solids_and_keeps_the_layered_text():
    molecular = _applied(DISPERSION_ZERO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID)
    layered = _applied(DISPERSION_TWO_DIMENSIONAL_CONNECTIVITY_CONSIDERATION_ID)

    assert main._method_consideration_browser_name(molecular) == "van der Waals correction applied"
    assert main._method_consideration_browser_summary(molecular).startswith(
        "Likely molecular solid detected (discrete molecules with no bonds between them). "
        "The van der Waals correction has been included automatically in the "
    )
    assert main._method_consideration_browser_summary(layered).startswith(
        "Likely 2-dimensional structure detected. The van der Waals correction has been "
        "included automatically in the "
    )
