"""Structure-search admission (v1-v5): fixed composition, mapped POTCARs.

History: up to v1.11.0 (feb3628, admission v4) the POTCAR pins were BMD's
PBE generator symbols and KresolStart had limits on steps 4-5. Admission v5
(USPEX PR D) maps MP24's POTCARs and checks only the KresolStart count; the
pins below changed for that reason.
"""

import pytest

from backend.structure_search import admission
from backend.structure_search.admission import (
    ADMISSION_POLICY_ID,
    StructureSearchAdmissionError,
    require_admissible_search,
)
from backend.structure_search.potcar import bmd_potcar_symbol, bmd_potcar_symbols
from backend.structure_search.spec import StructureSearchSpec


def _spec(elements=("Si", "O"), counts=(1, 2), **overrides):
    values = dict(
        elements=elements,
        counts=counts,
        min_atoms=sum(counts),
        max_atoms=4 * sum(counts),
        num_generations=10,
        stop_criterion=5,
        kresol_start=(0.12, 0.10, 0.08, 0.04, 0.020),
        walltime="24:00:00",
    )
    values.update(overrides)
    return StructureSearchSpec(**values)


@pytest.mark.parametrize(
    ("elements", "counts"),
    [(("Si", "O"), (1, 2)), (("Mg", "Si", "O"), (2, 1, 4)), (("C",), (8,)), (("Ga", "As"), (1, 1))],
)
def test_supported_searches_are_admitted(elements, counts):
    spec = _spec(elements, counts)
    assert require_admissible_search(spec) is spec


def _code(spec):
    with pytest.raises(StructureSearchAdmissionError) as excinfo:
        require_admissible_search(spec)
    error = excinfo.value
    assert error.diagnostic["policy_id"] == ADMISSION_POLICY_ID
    assert error.diagnostic["code"] == error.code
    assert error.message
    return error


def test_only_fixed_composition_bulk_searches():
    error = _code(_spec(calculation_type=301))
    assert error.code == admission.UNSUPPORTED_CALCULATION_TYPE_CODE
    assert "301" in error.message


def test_only_pbe():
    assert _code(_spec(theory="hse06")).code == admission.UNSUPPORTED_THEORY_CODE


def test_spin_polarised_request_rejected():
    assert _code(_spec(spin_polarized=True)).code == admission.SPIN_POLARIZED_NOT_SUPPORTED_CODE


def test_unknown_element_rejected():
    error = _code(_spec(("Si", "Xx"), (1, 2)))
    assert error.code == admission.UNKNOWN_ELEMENT_CODE
    assert error.diagnostic["elements"] == ["Xx"]


def test_element_without_bmd_potcar_rejected():
    assert bmd_potcar_symbol("Og") is None
    error = _code(_spec(("Si", "Og"), (1, 1)))
    assert error.code == admission.NO_POTCAR_MAPPING_CODE


def test_potcar_symbols_follow_the_mp24_table():
    # Admission v5: MP24's POTCAR choices (v1.11.0 pinned BMD's PBE generator
    # symbols Ni, Fe, Ti_sv, Mo_sv, V_sv, Bi_d here).
    assert bmd_potcar_symbols(["Ni", "Fe", "Ti", "W", "Mo", "V", "Bi", "O"]) == {
        "Ni": "Ni_pv", "Fe": "Fe_pv", "Ti": "Ti_pv", "W": "W_sv",
        "Mo": "Mo_pv", "V": "V_pv", "Bi": "Bi", "O": "O",
    }
    with pytest.raises(KeyError):
        bmd_potcar_symbols(["Og"])


def test_potcar_symbols_match_the_r2scan_standard_generator():
    """The search uses exactly the POTCARs the r2SCAN standard's relaxation of the same elements writes.

    Admission v5: compared with MP24's generator (``r2scan_standard``); up
    to v1.11.0 it was compared with BMD's PBE relaxation generator.
    """

    import warnings

    from pymatgen.core import Lattice, Structure

    from backend.calculations import r2scan_standard
    from backend.calculations.models import Modifier
    from backend.calculations.potcar_record import input_set_potcar_symbols

    structure = Structure(
        Lattice.cubic(6.0),
        ["Mg", "Si", "O", "Ti"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]],
    )
    stage = r2scan_standard.standard_stage("relax", {Modifier.SPIN_POLARIZED})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        input_set = r2scan_standard.input_set_generator(stage, ncore=4).get_input_set(structure, potcar_spec=True)
    expected = {symbol.split("_")[0]: symbol for symbol in input_set_potcar_symbols(input_set)}
    assert expected == {"Mg": "Mg_pv", "Si": "Si", "O": "O", "Ti": "Ti_pv"}
    assert bmd_potcar_symbols(expected) == expected


# --- v2 scope: ambient pressure, plain PBE, size limits, ladder ---------------

@pytest.mark.parametrize("pressure", [10, 0.5, -1])
def test_nonzero_pressure_rejected(pressure):
    error = _code(_spec(external_pressure_gpa=pressure))
    assert error.code == admission.PRESSURE_NOT_SUPPORTED_CODE


def test_zero_pressure_admitted():
    spec = _spec(external_pressure_gpa=0)
    assert require_admissible_search(spec) is spec


@pytest.mark.parametrize(
    ("elements", "counts"),
    [
        (("Au",), (4,)),             # SOC (the validation case)
        (("Au", "Al"), (1, 2)),      # SOC with a non-SOC element
        (("Bi", "Se"), (2, 3)),      # SOC, heavy p-block
        (("Fe", "O"), (2, 3)),       # spin polarisation and DFT+U
        (("Ti", "O"), (1, 2)),       # spin screen
        (("Ce", "O"), (1, 2)),       # spin and SOC
        (("Ir", "O"), (1, 2)),       # spin and SOC
        (("W", "O"), (1, 2)),        # DFT+U and SOC
        (("Mn", "Si"), (1, 1)),      # spin polarisation
    ],
)
def test_compositions_bmd_treats_automatically_are_admitted(elements, counts):
    # Version 4: no composition is refused for BMD's automatic treatments. Version 5: none is applied.
    spec = _spec(elements, counts)
    assert require_admissible_search(spec) is spec


def test_too_many_elements_rejected():
    error = _code(_spec(("Li", "Na", "K", "Rb", "Cs"), (1, 1, 1, 1, 1)))
    assert error.code == admission.TOO_MANY_ELEMENTS_CODE


def test_cell_size_limit():
    assert require_admissible_search(_spec(("Si",), (1,), min_atoms=1, max_atoms=admission.MAX_CELL_ATOMS))
    error = _code(_spec(("Si",), (1,), min_atoms=1, max_atoms=admission.MAX_CELL_ATOMS + 1))
    assert error.code == admission.CELL_TOO_LARGE_CODE


def test_generation_limit():
    error = _code(_spec(num_generations=admission.MAX_GENERATIONS + 1))
    assert error.code == admission.TOO_MANY_GENERATIONS_CODE


@pytest.mark.parametrize(
    ("kresol", "code"),
    [
        ((0.1, 0.06), "step_count_mismatch"),
        ((0.12, 0.10, 0.08, 0.04, 0.020, 0.01), "step_count_mismatch"),
    ],
)
def test_kpoints_must_match_the_ladder(kresol, code):
    # Admission v5: one KresolStart value per step; steps 3-5 run KSPACING per
    # candidate, so v1.11.0's limits on steps 4-5 (kresol_coarser_than_bmd_policy) are gone.
    from backend.structure_search.incar_policy import IncarPolicyError

    with pytest.raises(IncarPolicyError) as excinfo:
        require_admissible_search(_spec(kresol_start=kresol))
    assert excinfo.value.code == code


@pytest.mark.parametrize("kresol", [(0.12, 0.10, 0.08, 0.06, 0.04), (0.12, 0.10, 0.08, 0.04, 0.05)])
def test_kresol_of_the_kspacing_steps_is_not_limited(kresol):
    spec = _spec(kresol_start=kresol)
    assert require_admissible_search(spec) is spec


def test_scope_record():
    record = admission.admission_scope_record()
    # Admission v5: no composition-level treatments (v4 applied resolve_composition_treatments).
    assert record["policy_version"] == admission.ADMISSION_POLICY_VERSION == 5
    assert record["external_pressure_gpa"] == 0.0
    assert record["spin_polarized"] is False
    assert record["composition_screens"] == []
    assert record["applied_treatments"] == []
    assert record["not_applied"] == ["DFT+U", "DFT-D3 dispersion", "SOC (finalists only)"]
    assert "incar_policy version 6" in record["method"]
    assert record["limits"]["status"] == "provisional"
