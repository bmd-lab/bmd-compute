"""BMD static k-point standard (bmd_compute.static_kpoints v1)."""

import json
import math

import pytest
from monty.json import MontyDecoder
from pymatgen.core import Lattice, Structure

from backend.calculations import dft_u_policy, static_kpoints
from backend.calculations.models import Modifier, StageType
from backend.calculations.vasp_stage_definitions import stage_definition
from backend.workflows import build_static_input_set_generator


def _fcc_primitive(a, species):
    lattice = Lattice([[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]])
    if len(species) == 1:
        return Structure(lattice, species, [[0, 0, 0]])
    return Structure(lattice, species, [[0, 0, 0], [0.5, 0.5, 0.5]])


def _bct_setting(a, species):
    # a/2[110], a/2[-110], a[001]: the 2-formula-unit setting of the same fcc crystal.
    lattice = Lattice([[a / 2, a / 2, 0], [-a / 2, a / 2, 0], [0, 0, a]])
    coords = [[0, 0, 0], [0.5, 0.5, 0.5]]
    if len(species) == 1:
        return Structure(lattice, species * 2, coords)
    # Rock salt: anion at a/2 along c above each cation.
    return Structure(
        lattice,
        [species[0], species[0], species[1], species[1]],
        coords + [[0, 0, 0.5], [0.5, 0.5, 0.0]],
    )


# Meshes of the runs that validated the rule on POWER (Dec 2026, V4: Cu, Si
# and MgO in two cell settings of one crystal; lattice parameters as run).
VALIDATED = [
    ("Cu primitive", _fcc_primitive(3.63, ["Cu"]), (24, 24, 24)),
    ("Cu 2-atom bct setting", _bct_setting(3.63, ["Cu"]), (20, 20, 14)),
    ("MgO primitive", _fcc_primitive(4.25, ["Mg", "O"]), (21, 21, 21)),
    ("MgO 4-atom setting", _bct_setting(4.25, ["Mg", "O"]), (17, 17, 12)),
]


@pytest.mark.parametrize("label,structure,mesh", VALIDATED, ids=[row[0] for row in VALIDATED])
def test_rule_reproduces_validated_meshes(label, structure, mesh):
    assert static_kpoints.static_mesh(structure) == mesh


def test_si_validated_meshes():
    si = Structure(
        Lattice([[0, 2.735, 2.735], [2.735, 0, 2.735], [2.735, 2.735, 0]]),
        ["Si", "Si"],
        [[0, 0, 0], [0.25, 0.25, 0.25]],
    )
    assert static_kpoints.static_mesh(si) == (16, 16, 16)
    bct = Structure(Lattice([[2.735, 2.735, 0], [-2.735, 2.735, 0], [0, 0, 5.47]]), ["Si"], [[0, 0, 0]])
    assert static_kpoints.static_mesh(bct) == (13, 13, 10)


def test_rule_is_the_ceil_rule_without_two_pi():
    structure = Structure(Lattice.orthorhombic(3.0, 4.7, 11.3), ["Si"], [[0, 0, 0]])
    expected = tuple(math.ceil((1 / length) / 0.020) for length in (3.0, 4.7, 11.3))
    assert static_kpoints.static_mesh(structure) == expected


def test_exact_integer_ratio_is_not_rounded_up():
    # |b| = 1 / 2.5 = 0.4 1/A, exactly 20 x 0.020.
    structure = Structure(Lattice.cubic(2.5), ["Po"], [[0, 0, 0]])
    assert static_kpoints.static_mesh(structure) == (20, 20, 20)


def test_large_cell_keeps_at_least_one_subdivision():
    structure = Structure(Lattice.cubic(80.0), ["H"], [[0, 0, 0]])
    assert static_kpoints.static_mesh(structure) == (1, 1, 1)


def test_kpoints_are_gamma_centred_and_labelled():
    kpoints = static_kpoints.static_kpoints(VALIDATED[0][1])
    assert kpoints.style.name == "Gamma"
    assert tuple(kpoints.kpts[0]) == (24, 24, 24)
    assert "bmd_compute.static_kpoints/1" in kpoints.comment


def test_pbe_static_uses_the_rule_for_the_structure_it_runs_on():
    submitted = VALIDATED[0][1]
    generator = build_static_input_set_generator(submitted)
    assert type(generator).__name__ == static_kpoints.GENERATOR_CLASS_NAME

    assert tuple(generator.get_input_set(submitted, potcar_spec=True).kpoints.kpts[0]) == (24, 24, 24)
    # A different structure at run time (e.g. after a relaxation) gets its own mesh.
    relaxed = submitted.copy()
    relaxed.scale_lattice(submitted.volume * 1.3)
    mesh = tuple(generator.get_input_set(relaxed, potcar_spec=True).kpoints.kpts[0])
    assert mesh == static_kpoints.static_mesh(relaxed) != (24, 24, 24)


def test_preparatory_static_uses_the_rule():
    structure = VALIDATED[2][1]
    generator = build_static_input_set_generator(structure, intent="prep")
    assert tuple(generator.get_input_set(structure, potcar_spec=True).kpoints.kpts[0]) == (21, 21, 21)


def test_hse_static_keeps_its_existing_mesh():
    structure = VALIDATED[0][1]
    generator = build_static_input_set_generator(structure, hse=True)
    assert type(generator).__name__ == "StaticSetGenerator"
    assert tuple(generator.get_input_set(structure, potcar_spec=True).kpoints.kpts[0]) != (24, 24, 24)


def test_explicit_mesh_and_gamma_only_take_precedence():
    structure = VALIDATED[0][1]
    explicit = build_static_input_set_generator(structure, kpoints={"mode": "mesh", "value": [3, 3, 3]})
    assert tuple(explicit.get_input_set(structure, potcar_spec=True).kpoints.kpts[0]) != (24, 24, 24)
    gamma = build_static_input_set_generator(structure, modifiers={Modifier.GAMMA_ONLY})
    assert tuple(gamma.get_input_set(structure, potcar_spec=True).kpoints.kpts[0]) == (1, 1, 1)


def test_generator_round_trips_through_serialisation():
    generator = build_static_input_set_generator(VALIDATED[0][1])
    document = json.loads(json.dumps(generator.as_dict()))
    assert document["@module"] == "backend.calculations.static_kpoints"
    restored = MontyDecoder().process_decoded(document)
    assert type(restored).__name__ == static_kpoints.GENERATOR_CLASS_NAME


def test_frozen_dft_u_variant_resolves_by_name():
    cls = getattr(dft_u_policy, "FrozenDftU" + static_kpoints.GENERATOR_CLASS_NAME)
    assert issubclass(cls, static_kpoints.bmd_static_generator_class())


def test_stage_definition_and_record_describe_the_rule():
    policy = stage_definition(StageType.STATIC).kpoints_policy
    assert policy["mode"] == "bmd_compute.static_kpoints/1"
    assert policy["default_parameters"] == {"spacing_per_angstrom": 0.020}
    record = static_kpoints.rule_record()
    assert record["spacing_per_angstrom"] == 0.020
    assert record["lab_decision"]["decided_by"] == "Lee Burton"
