"""One POTCAR table per calculation (r2SCAN spec section 2.6, PR 7).

Since v2.0.0 every calculation uses the MP24 table: the r2SCAN standard, the
HSE06 density of states and band structure on its geometry, and the PBE
phonon exception. A Custom PBE DOS or band structure with its PBE precursors
(decision D1) keeps atomate2's table. v1.11.0 used atomate2's table for every
PBE and HSE06 stage. Phonons of structures with an ``_h`` lanthanide POTCAR
are refused (spec section 3, Lee Burton, 27 Dec 2026).
"""

from __future__ import annotations

import warnings

import pytest

import main
from backend.calculations.geometry_relaxation import stage_potcar_record
from backend.calculations.models import StageSpec, StageType, Theory, WorkflowSpec
from backend.calculations.potcar_symbol_set import (
    ATOMATE2_SYMBOL_SET,
    MP24_SYMBOL_SET,
    PHONONS_H_LANTHANIDE_CODE,
    workflow_potcar_symbol_set,
)
from backend.calculations.registry import CalculationValidationError
from backend.structure_search.potcar import bmd_potcar_symbol
from compute_api.projection import plan_stage_previews

NIO_POSCAR = """NiO
1.0
0.0 2.085 2.085
2.085 0.0 2.085
2.085 2.085 0.0
Ni O
1 1
direct
0.0 0.0 0.0
0.5 0.5 0.5
"""
MGO_POSCAR = NIO_POSCAR.replace("NiO", "MgO", 1).replace("Ni O", "Mg O")
NDN_POSCAR = NIO_POSCAR.replace("NiO", "NdN", 1).replace("Ni O", "Nd N").replace("2.085", "2.58")
LAN_POSCAR = NDN_POSCAR.replace("NdN", "LaN", 1).replace("Nd N", "La N")


def _plan(structure, *, desired_output=None, custom=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return main.plan_calculation_request(
            structure_text=structure, fmt="poscar", desired_output=desired_output, custom_workflow=custom
        )


def _previews(plan):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return plan_stage_previews(plan)


def _stage(stage_type, theory="pbesol", options=None):
    return {"stage_type": stage_type, "theory": theory, "modifiers": [], "options": options or {}}


def _symbols(record):
    return [item["symbol"] for item in record["potcars"]]


@pytest.mark.parametrize(
    ("stages", "expected"),
    [
        # PBE chains: records before v3.0.0 (PBE is refused for new calculations).
        ([(StageType.STATIC, Theory.PBE), (StageType.DOS, Theory.PBE)], ATOMATE2_SYMBOL_SET),
        ([(StageType.STATIC, Theory.PBE), (StageType.BAND_STRUCTURE, Theory.PBE)], ATOMATE2_SYMBOL_SET),
        # PBEsol chains use MP24's choices (r2SCAN spec section 13, A1).
        ([(StageType.STATIC, Theory.PBESOL), (StageType.DOS, Theory.PBESOL)], MP24_SYMBOL_SET),
        ([(StageType.STATIC, Theory.PBESOL), (StageType.BAND_STRUCTURE, Theory.PBESOL)], MP24_SYMBOL_SET),
        ([(StageType.RELAX, Theory.PBESOL), (StageType.PHONON_FORCES, Theory.PBESOL)], MP24_SYMBOL_SET),
        ([(StageType.STATIC, Theory.HSE06), (StageType.DOS, Theory.HSE06)], MP24_SYMBOL_SET),
        ([(StageType.STATIC, Theory.PBE), (StageType.DOS, Theory.HSE06)], MP24_SYMBOL_SET),
        ([(StageType.RELAX, Theory.PBE), (StageType.PHONON_FORCES, Theory.PBE)], MP24_SYMBOL_SET),
        ([(StageType.STATIC, Theory.HSE06)], MP24_SYMBOL_SET),
    ],
)
def test_the_last_stage_decides_the_table(stages, expected):
    workflow = WorkflowSpec([StageSpec(stage_type, theory) for stage_type, theory in stages])
    assert workflow_potcar_symbol_set(workflow) == expected


@pytest.mark.parametrize("desired_output", ["electronic_dos", "electronic_band_structure"])
def test_hse06_stages_use_the_mp24_potcars_of_the_r2scan_geometry(desired_output):
    plan = _plan(NIO_POSCAR, desired_output=desired_output)
    static = plan.workflow_spec.stages[2]
    assert (static.stage_type, static.theory) == (StageType.STATIC, Theory.HSE06)
    record = stage_potcar_record(static)
    # MP24: Ni_pv (v1.11.0, atomate2's table: Ni).
    assert _symbols(record) == [bmd_potcar_symbol("Ni"), bmd_potcar_symbol("O")] == ["Ni_pv", "O"]
    assert record["metadata"]["symbol_set"] == MP24_SYMBOL_SET
    for preview in _previews(plan):
        assert str(preview["input_set"].potcar).split() == ["Ni_pv", "O"], preview["label"]


def test_phonon_relaxation_and_forces_use_the_mp24_potcars():
    plan = _plan(MGO_POSCAR, desired_output="phonons")
    records = [stage_potcar_record(stage) for stage in plan.workflow_spec.stages]
    # MP24: Mg_pv (v1.11.0, atomate2's table: Mg); relaxation and forces alike.
    assert [_symbols(record) for record in records] == [["Mg_pv", "O"]] * 3
    assert {record["metadata"]["symbol_set"] for record in records} == {MP24_SYMBOL_SET}
    for preview in _previews(plan):
        assert str(preview["input_set"].potcar).split() == ["Mg_pv", "O"], preview["label"]


def test_a_custom_pbesol_dos_chain_uses_the_mp24_potcars():
    # r2SCAN spec section 13, A1 (v2.0.0: a Custom PBE DOS chain kept atomate2's Ni, O).
    plan = _plan(NIO_POSCAR, custom={"stages": [_stage("static"), _stage("dos")]})
    record = stage_potcar_record(plan.workflow_spec.stages[0])
    assert _symbols(record) == ["Ni_pv", "O"]
    assert record["metadata"]["symbol_set"] == MP24_SYMBOL_SET
    for preview in _previews(plan):
        assert str(preview["input_set"].potcar).split() == ["Ni_pv", "O"], preview["label"]


def test_a_custom_pbe_chain_is_refused_for_new_calculations():
    with pytest.raises(CalculationValidationError) as excinfo:
        _plan(NIO_POSCAR, custom={"stages": [_stage("static", "pbe"), _stage("dos", "pbe")]})
    assert excinfo.value.diagnostic["code"] == "retired_theory_for_new_calculations"


def _custom_phonons():
    from backend.calculations import geometry_relaxation as gr

    return {"stages": [
        _stage("relax", options=gr.protocol_option(1)),
        _stage("relax", options=gr.protocol_option(2)),
        _stage("phonon_forces"),
    ]}


def test_phonons_of_an_h_lanthanide_compound_are_refused():
    # A Custom phonon workflow adds no automatic treatment, so only the _h
    # rule stops it. (The Phonons Desired Output already refuses every
    # lanthanide through the spin screen and SOC, before the POTCARs are read.)
    with pytest.raises(CalculationValidationError) as excinfo:
        _plan(NDN_POSCAR, custom=_custom_phonons())
    assert excinfo.value.diagnostic["code"] == PHONONS_H_LANTHANIDE_CODE
    assert excinfo.value.diagnostic["potcar_symbols"] == ["Nd_h"]
    assert "Nd_h" in str(excinfo.value)
    with pytest.raises(CalculationValidationError):
        _plan(NDN_POSCAR, desired_output="phonons")


def test_the_refusal_is_for_phonons_and_h_datasets_only():
    # The r2SCAN standard and HSE06 run the _h datasets (spec section 2.6).
    for output in ("relaxed_energy", "electronic_dos"):
        assert _plan(NDN_POSCAR, desired_output=output).workflow_spec.stages
    # La has no _h dataset in the MP24 table.
    assert bmd_potcar_symbol("La") == "La"
    assert _plan(LAN_POSCAR, custom=_custom_phonons()).workflow_spec.stages


def test_the_website_states_the_standard_and_its_limitations():
    # r2SCAN spec sections 2.5 (a) and 4.4 (PR 7): the same wording as the Methods text.
    from starlette.requests import Request

    from publication_methods.render import standard_statement

    statement = standard_statement()
    assert statement["wording"] == (
        "r2SCAN with the Materials Project r2SCAN workflow (atomate2 0.1.5 MP24DoubleRelaxStaticMaker, "
        "pymatgen-core 2026.7.16 MP24RelaxSet/MP24StaticSet), unmodified, applied consistently to every "
        "calculation."
    )
    request = Request({"type": "http", "method": "POST", "path": "/build-workflow", "headers": []})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        response = main.build_workflow(
            request, structure=MGO_POSCAR, fmt="poscar", purpose=None, theory=None, modifiers=None,
            cpus=None, memory_gb=None, walltime=None, queue=None, workflow_spec_json=None,
            workflow="relaxed_energy", method=None,
        )
    page = response.body.decode()
    assert "BMD standard: r2SCAN with the Materials Project r2SCAN workflow" in page
    assert "underbound" in page and "self-interaction error" in page
    # r2SCAN spec section 13.4 (v2.0.0: "phonons (PBE) and Custom PBE density of states ...").
    assert ("The declared exceptions are phonons (PBEsol) and Custom PBEsol density of states and band "
            "structure;") in page
    assert "stricter" not in page
