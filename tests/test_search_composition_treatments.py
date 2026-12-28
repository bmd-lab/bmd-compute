"""Composition-level treatments for structure searches (policy v8).

The USPEX stack (#97-#99) builds a search's shared INCARs by resolving BMD's
automatic treatments on a placeholder cell of the formula unit
(``structure_search/incar_policy._bmd_stage_incars``: cubic a = 4 N A, atoms
on the body diagonal) and refuses any applied treatment outside
``COMPOSITION_TREATMENTS``. Every such placeholder reads zero-dimensional, so
the full resolver would apply the 0D DFT-D3 trigger (#101), and from policy
v8 it would also apply always-on spin; both would refuse every search, or
leak ``ISPIN = 2`` into every search step.

``resolve_composition_treatments`` returns only the composition-level
treatments (element-screen spin, DFT+U, SOC). This file simulates the
stack's placeholder path on main. At rebase onto the stack, switch
``_bmd_stage_incars`` to ``resolve_composition_treatments`` and keep
``STACK_COMPOSITION_TREATMENTS`` below equal to the stack's constant.
"""

from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

from backend.calculations.default_treatments import (
    resolve_composition_treatments,
    resolve_default_treatments,
)
from backend.calculations.geometry_relaxation import (
    freeze_plane_wave_cutoffs,
    protocol_relaxation_stages,
)
from backend.calculations.method_considerations import (
    SPIN_TRIGGER_ELEMENT_CLASSES,
    composition_method_consideration_payload,
)
from backend.calculations.models import Modifier, StageSpec, StageType, Theory, WorkflowSpec
from backend.generated_inputs import generated_input_stage_previews
from backend.structure_dimensionality import observe_structure_dimensionality

# The USPEX stack's incar_policy.COMPOSITION_TREATMENTS (claude/finalist-selection).
STACK_COMPOSITION_TREATMENTS = (
    "spin.composition_screen",
    "dftu.mp_oxide_fluoride",
    "soc.heavy_elements",
)
POTCAR_FUNCTIONAL = "PBE_64"


def placeholder_structure(elements, counts):
    """Copy of the stack's ``incar_policy._placeholder_structure``."""

    species = [element for element, count in zip(elements, counts) for _ in range(count)]
    total = len(species)
    coords = [[i / total] * 3 for i in range(total)]
    return Structure(Lattice.cubic(4.0 * total), species, coords)


def search_base_workflow():
    """The stack's base: BMD Standard Geometry Relaxation then PBE Static."""

    return WorkflowSpec(stages=(
        *protocol_relaxation_stages(),
        StageSpec(stage_type=StageType.STATIC, theory=Theory.PBE),
    ))


COMPOSITIONS = [
    (("Au",), (1,)),
    (("Si",), (2,)),
    (("Li", "O"), (2, 1)),
    (("Mg", "O"), (1, 1)),
    (("Na", "Cl"), (1, 1)),
    (("C",), (2,)),
    (("Fe", "O"), (1, 1)),
    (("Pb", "Te"), (1, 1)),
    (("Ir",), (1,)),
]


def _applied_ids(resolution):
    return {treatment.consideration_id for treatment in resolution.applied_treatments}


@pytest.mark.parametrize(("elements", "counts"), COMPOSITIONS)
def test_placeholder_cells_read_zero_dimensional_so_the_full_resolver_breaks_searches(elements, counts):
    structure = placeholder_structure(elements, counts)

    assert observe_structure_dimensionality(structure).dimensionality == 0
    applied = _applied_ids(resolve_default_treatments(structure, search_base_workflow()))
    assert "spin.always_on" in applied
    assert "dispersion.zero_dimensional_connectivity" in applied
    assert not applied <= set(STACK_COMPOSITION_TREATMENTS)


@pytest.mark.parametrize(("elements", "counts"), COMPOSITIONS)
def test_composition_resolver_returns_only_the_stack_allowlist(elements, counts):
    structure = placeholder_structure(elements, counts)
    resolution = resolve_composition_treatments(structure, search_base_workflow())

    assert _applied_ids(resolution) <= set(STACK_COMPOSITION_TREATMENTS)
    assert resolution.omitted_treatments == ()
    assert all(
        Modifier.DISPERSION not in stage.modifiers
        for stage in resolution.resolved_workflow.stages
    )


@pytest.mark.parametrize(("elements", "counts"), COMPOSITIONS)
def test_search_spin_follows_the_element_screen(elements, counts):
    structure = placeholder_structure(elements, counts)
    resolution = resolve_composition_treatments(structure, search_base_workflow())
    screened = any(element in SPIN_TRIGGER_ELEMENT_CLASSES for element in elements)

    spin_stages = [
        Modifier.SPIN_POLARIZED in stage.modifiers
        for stage in resolution.resolved_workflow.stages
    ]
    assert spin_stages == [screened] * len(spin_stages)
    assert ("spin.composition_screen" in _applied_ids(resolution)) is screened


@pytest.mark.parametrize(
    ("elements", "counts", "ispin"),
    [(("Si",), (2,), 1), (("Mg", "O"), (1, 1), 1), (("Fe", "O"), (1, 1), 2)],
)
def test_generated_search_inputs_do_not_leak_always_on_spin(elements, counts, ispin):
    structure = placeholder_structure(elements, counts)
    resolution = resolve_composition_treatments(structure, search_base_workflow())
    frozen = freeze_plane_wave_cutoffs(
        structure,
        resolution.resolved_workflow,
        potcar_functional=POTCAR_FUNCTIONAL,
    )
    previews = generated_input_stage_previews(
        structure,
        frozen,
        potcar_functional=POTCAR_FUNCTIONAL,
    )

    for preview in (previews[0], previews[2]):  # pass 1 and the static
        incar = dict(preview["input_set"].incar)
        assert incar.get("ISPIN", 1) == ispin
        assert "IVDW" not in incar


def test_composition_payload_never_evaluates_connectivity(monkeypatch):
    def forbidden(structure):
        raise AssertionError("composition-level considerations must not read connectivity")

    monkeypatch.setattr(
        "backend.calculations.method_considerations.observe_structure_dimensionality",
        forbidden,
    )
    payload = composition_method_consideration_payload(placeholder_structure(("Fe", "O"), (1, 1)))

    assert [item["id"] for item in payload["considerations"]] == [
        "spin.composition_screen",
        "dftu.mp_oxide_fluoride",
    ]
    assert payload["structure_observations"] == {}
    # policy 9 (r2SCAN switch); the composition-level rules are unchanged (v1.11.0: 8).
    assert payload["policy_version"] == 9
