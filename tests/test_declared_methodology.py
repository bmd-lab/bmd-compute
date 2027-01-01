"""The methodology declared in docs/methodology.md, checked against generated inputs.

These tests pin the scientifically meaningful v1 values, including those the
pinned atomate2/pymatgen stack supplies, so that a dependency change cannot
alter them silently. They test values, not prose.
"""

from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Kpoints
from pymatgen.symmetry.bandstructure import HighSymmKpath

from backend.calculations.default_treatments import (
    DFT_U_STAGE_TYPES,
    SOC_EXCLUDED_STAGE_TYPES,
    resolve_default_treatments,
)
from backend.calculations.method_considerations import SOC_TRIGGER_CLASSES, SPIN_TRIGGER_CLASSES
from backend.calculations.models import Modifier, StageSpec, StageType, Theory, WorkflowSpec
from backend.calculations.registry import desired_output_workflow_spec
from backend.generated_inputs import generated_input_stage_previews
from backend.workflows import (
    build_band_structure_input_set_generator,
    build_dos_input_set_generator,
)
from backend.parser import parse_structure
from test_automatic_dft_u import NIO, build_route, job_maker, runtime_jobs
from test_automatic_soc import BI_POSCAR
from test_structure_dimensionality import sns2_structure


SI = Structure(
    Lattice([[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]),
    ["Si", "Si"],
    [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
)
TIO2 = Structure.from_spacegroup(
    "P4_2/mnm", Lattice.tetragonal(4.594, 2.959), ["Ti", "O"], [[0, 0, 0], [0.305, 0.305, 0]]
)

# The BMD standard's common settings on every stage (bmd_compute.common_vasp_settings/1,
# Lee Burton, 28 Dec 2026). History: up to v1.11.0 (feb3628) ENCUT was
# species-dependent on relaxations (550 eV with the SYNTHETIC ENMAX = 400 eV),
# 620 eV on PBE statics, DOS, band structures and HSE06 stages, and 700 eV on
# the HSE06 static after the adaptive geometry convergence; ENAUG was unset and
# LORBIT unset on relaxations.
COMMON_SETTINGS = {"ENCUT": 680, "ENAUG": 1360, "LORBIT": 11}
COMMON = {"EDIFF": 1e-6, "PREC": "Accurate", "LREAL": False, "LASPH": True, "ADDGRID": True, "NELM": 200, **COMMON_SETTINGS}
# BMD Standard Geometry Relaxation v1 (bmd_compute.geometry_relaxation/1).
RELAX_COMMON = {**COMMON, "ADDGRID": None}
PBE_RELAX = {
    "IBRION": 2,
    "ISIF": 3,
    "NSW": 99,
    "ALGO": "Fast",
    "ISMEAR": 0,
    "SIGMA": 0.2,
}
RELAX_PASS_1 = {"EDIFF": 1e-6, "EDIFFG": -0.01}
RELAX_PASS_2 = {"EDIFF": 1e-7, "EDIFFG": -0.001}
PBE_STATIC = {"ALGO": "Normal", "ISMEAR": -5, "SIGMA": 0.05, "NEDOS": 4001, "LORBIT": 11}
HSE06 = {"LHFCALC": True, "AEXX": 0.25, "HFSCREEN": 0.2}
# The r2SCAN standard (BMD standard 3; methodology.md section 3): the MP24 sets' values.
MP24_COMMON = {
    "ENCUT": 680, "ENAUG": 1360, "EDIFF": 1e-5, "ALGO": "Normal", "PREC": "Accurate", "LREAL": False,
    "LASPH": True, "LMIXTAU": True, "LMAXMIX": 6, "NELM": 200, "SIGMA": 0.05, "KSPACING": 0.22,
}
MP24_RELAX = {**MP24_COMMON, "IBRION": 2, "ISIF": 3, "EDIFFG": -0.02, "NSW": 99, "ISMEAR": 0}
MP24_STATIC = {**MP24_COMMON, "NSW": 0, "ISMEAR": -5, "LELF": True, "KPAR": 1}
HSE06_STATIC = {**HSE06, "ALGO": "Damped", "TIME": 0.4, "PRECFOCK": "Accurate", "ISMEAR": 0, "SIGMA": 0.05}
HSE06_DOS = {**HSE06, "ALGO": "Normal", "PRECFOCK": "Fast", "ISMEAR": -5, "NEDOS": 4001, "NELMIN": 5}
HSE06_BAND = {**HSE06, "ALGO": "Normal", "PRECFOCK": "Fast", "ISMEAR": 0, "SIGMA": 0.01, "NELMIN": 5}

DECLARED_SPIN_SCREEN = {
    "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Mo", "Tc", "Ru", "Rh", "Re", "Os", "Ir",
    "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
}
DECLARED_SOC_SCREEN = (
    {"Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd"}
    | {"Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"}
    | {"La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"}
    | {"Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr"}
    | {"Tl", "Pb", "Bi", "Po"}
)


def stages(structure, workflow):
    # As planning does: the species-dependent cutoff is resolved first.
    from backend.calculations.geometry_relaxation import freeze_potcar_records

    workflow = freeze_potcar_records(structure, workflow, potcar_functional="PBE_64")
    return generated_input_stage_previews(structure, workflow, resources={"ntasks": 24})


def assert_incar(incar, expected):
    for key, value in expected.items():
        assert incar.get(key) == value, (key, incar.get(key), value)


def custom(*stage_specs):
    return WorkflowSpec(list(stage_specs), recipe="custom")


def pbe_dos_chain():
    """The Custom PBE DOS chain (decision D1): from r2SCAN spec PR 7 the one plan,
    besides Phonons, with the two-pass PBE relaxation, on atomate2's POTCARs."""

    from backend.calculations.geometry_relaxation import protocol_relaxation_stages

    return custom(*protocol_relaxation_stages(Theory.PBE), StageSpec(StageType.STATIC, Theory.PBE),
                  StageSpec(StageType.DOS, Theory.PBE))


# --- 1. Desired Outputs ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("desired_output", "sequence"),
    [
        # BMD standard 3: the r2SCAN standard's jobs (v1.11.0 ran PBE here).
        ("energy_only", [("static", "r2scan")]),
        ("relaxed_structure", [("relax", "pbesol"), ("relax", "r2scan")]),
        ("relaxed_energy", [("relax", "pbesol"), ("relax", "r2scan"), ("static", "r2scan")]),
        # r2SCAN spec PR 7: HSE06 on the r2SCAN standard's geometry (v1.11.0: PBE, PBE).
        ("electronic_dos", [("relax", "pbesol"), ("relax", "r2scan"), ("static", "hse06"), ("dos", "hse06")]),
        (
            "electronic_band_structure",
            [("relax", "pbesol"), ("relax", "r2scan"), ("static", "hse06"), ("band_structure", "hse06")],
        ),
        # PBEsol, phonon workflow 4 (r2SCAN spec section 13; v2.0.0: PBE).
        ("phonons", [("relax", "pbesol"), ("relax", "pbesol"), ("phonon_forces", "pbesol")]),
    ],
)
def test_desired_output_stage_sequences(desired_output, sequence):
    workflow = desired_output_workflow_spec(desired_output)
    assert [(stage.stage_type.value, stage.theory.value) for stage in workflow.stages] == sequence


# --- 2. Automatic treatments ----------------------------------------------------------------


def test_automatic_treatment_screens_and_placement():
    assert {element for elements in SPIN_TRIGGER_CLASSES.values() for element in elements} == DECLARED_SPIN_SCREEN
    assert {element for elements in SOC_TRIGGER_CLASSES.values() for element in elements} == DECLARED_SOC_SCREEN
    assert SOC_EXCLUDED_STAGE_TYPES == {StageType.RELAX}
    assert DFT_U_STAGE_TYPES == {StageType.RELAX, StageType.STATIC}

    # r2SCAN spec PR 7: the electronic DOS has no PBE stage, so no +U (until
    # then its two PBE relaxations took it); the rule still places +U on the two
    # PBE relaxations.
    resolved = resolve_default_treatments(
        NIO, desired_output_workflow_spec("electronic_dos"), desired_output="electronic_dos"
    ).resolved_workflow
    assert [sorted(m.value for m in stage.modifiers) for stage in resolved.stages] == [["spin_polarized"]] * 4
    pbe_shape = resolve_default_treatments(NIO, WorkflowSpec(list(pbe_dos_chain().stages[:2]))).resolved_workflow
    assert [sorted(m.value for m in stage.modifiers) for stage in pbe_shape.stages] == [
        ["dft_u", "spin_polarized"],
        ["dft_u", "spin_polarized"],
    ]


def _resolved_previews(structure, desired_output):
    workflow = resolve_default_treatments(
        structure, desired_output_workflow_spec(desired_output), desired_output=desired_output
    ).resolved_workflow
    return stages(structure, workflow)


def test_two_dimensional_structure_gets_no_automatic_d3_on_a_new_plan():
    structure = sns2_structure()  # layered SnS2: two-dimensional bonded connectivity

    # The r2SCAN standard takes no dispersion correction (method considerations
    # policy 9, decision C); v1.11.0 gave the PBE Energy only IVDW = 12.
    (static,) = _resolved_previews(structure, "energy_only")
    assert "IVDW" not in static["input_set"].incar

    # From r2SCAN spec PR 7 the HSE06 DOS relaxes with the r2SCAN standard, so
    # no stage takes D3; the PBE relaxations of Phonons do (until PR 7, the DOS's).
    for preview in _resolved_previews(structure, "electronic_dos"):
        assert "IVDW" not in preview["input_set"].incar
    # r2SCAN spec section 13: no PBEsol stage takes D3, so Phonons do not either
    # (v2.0.0: the PBE phonon relaxations took IVDW = 12).
    for preview in _resolved_previews(structure, "phonons"):
        assert "IVDW" not in preview["input_set"].incar


def test_heavy_element_gets_automatic_soc_on_pbe_non_relaxation_stages_only():
    structure = parse_structure(BI_POSCAR)

    # HSE06 + SOC is closed to new calculations: the HSE06 stages keep HSE06
    # and omit SOC (recorded and shown as a red warning).
    first_pass, relax, hse_static, band = _resolved_previews(structure, "electronic_band_structure")
    assert "LSORBIT" not in first_pass["input_set"].incar
    assert "LSORBIT" not in relax["input_set"].incar
    for preview in (hse_static, band):
        assert "LSORBIT" not in preview["input_set"].incar
        assert preview["input_set"].incar["LHFCALC"] is True
        assert preview["vasp_executable"] == "vasp_std"

    (static,) = _resolved_previews(structure, "energy_only")
    assert static["input_set"].incar["LSORBIT"] is True
    assert static["vasp_executable"] == "vasp_ncl"


def test_d3_bj_is_ivdw_12_and_d3_zero_damping_is_ivdw_11():
    from backend.calculations.dispersion import dispersion_option_payload

    for method, ivdw in (("dftd3-bj", 12), ("dftd3", 11)):
        (preview,) = stages(
            SI,
            custom(StageSpec(StageType.STATIC, Theory.PBE, {Modifier.DISPERSION}, options=dispersion_option_payload(method))),
        )
        assert preview["input_set"].incar["IVDW"] == ivdw


# --- 3. Stage methodology ---------------------------------------------------------------------


def test_pbe_relaxation_and_static():
    # From BMD standard 3 the PBE relaxation is the declared PBE exceptions'
    # (here the Custom PBE DOS chain's; the HSE06 DOS's until spec PR 7) and the
    # PBE static a Custom PBE Static Energy; v1.11.0 checked them on Relaxed
    # structure and Energy only, PR 4 the static on the then-PBE phase-diagram
    # static (r2SCAN from spec PR 5).
    first_pass, final_pass, _, _ = stages(SI, pbe_dos_chain())
    assert_incar(first_pass["input_set"].incar, {**RELAX_COMMON, **PBE_RELAX, **RELAX_PASS_1, "ISPIN": 1})
    assert_incar(final_pass["input_set"].incar, {**RELAX_COMMON, **PBE_RELAX, **RELAX_PASS_2, "ISPIN": 1})
    (static,) = stages(SI, custom(StageSpec(StageType.STATIC, Theory.PBE)))
    assert_incar(static["input_set"].incar, {**COMMON, **PBE_STATIC, "NSW": 0, "ISPIN": 1})


def test_r2scan_standard_stages():
    pre_relax, relax, static = stages(SI, desired_output_workflow_spec("relaxed_energy"))
    assert_incar(pre_relax["input_set"].incar, {**MP24_RELAX, "GGA": "Ps"})
    assert "METAGGA" not in pre_relax["input_set"].incar
    assert_incar(relax["input_set"].incar, {**MP24_RELAX, "METAGGA": "R2scan"})
    assert_incar(static["input_set"].incar, {**MP24_STATIC, "METAGGA": "R2scan"})
    for preview in (pre_relax, relax, static):
        assert preview["input_set"].kpoints is None  # VASP builds the mesh from KSPACING
        for key in ("LDAU", "IVDW", "ADDGRID"):
            assert key not in preview["input_set"].incar, key


def test_ions_only_relaxation_uses_isif_2():
    (preview,) = stages(SI, custom(StageSpec(StageType.RELAX, Theory.PBE, {Modifier.IONS_ONLY})))
    assert preview["input_set"].incar["ISIF"] == 2


def test_pbe_dos_and_band_structure_are_non_self_consistent():
    _, dos = stages(SI, custom(StageSpec(StageType.STATIC, Theory.PBE), StageSpec(StageType.DOS, Theory.PBE)))
    assert_incar(dos["input_set"].incar, {**COMMON, "ICHARG": 11, "ISMEAR": -5})
    _, band = stages(
        SI, custom(StageSpec(StageType.STATIC, Theory.PBE), StageSpec(StageType.BAND_STRUCTURE, Theory.PBE))
    )
    assert_incar(band["input_set"].incar, {**COMMON, "ICHARG": 11, "ISMEAR": 0, "SIGMA": 0.05, "ISYM": 0})


def test_hse06_stages():
    _, relax, static, dos = stages(SI, desired_output_workflow_spec("electronic_dos"))
    assert "LHFCALC" not in relax["input_set"].incar
    # v1.11.0: the static's ENCUT floor was the highest relaxation cutoff the
    # adaptive geometry convergence could accept (700 eV with the SYNTHETIC metadata).
    assert_incar(static["input_set"].incar, {**COMMON, **HSE06_STATIC})
    assert_incar(dos["input_set"].incar, {**COMMON, **HSE06_DOS})
    assert "ICHARG" not in dos["input_set"].incar
    _, _, _, band = stages(SI, desired_output_workflow_spec("electronic_band_structure"))
    assert_incar(band["input_set"].incar, {**COMMON, **HSE06_BAND})
    assert "ICHARG" not in band["input_set"].incar

    (hse_relax,) = stages(SI, custom(StageSpec(StageType.RELAX, Theory.HSE06)))
    assert_incar(
        hse_relax["input_set"].incar,
        {**RELAX_COMMON, **PBE_RELAX, **RELAX_PASS_1, **HSE06, "ALGO": "Damped", "TIME": 0.4, "PRECFOCK": "Fast"},
    )


# --- 4. K-points ------------------------------------------------------------------------------


def _gamma_mesh(structure, density):
    return Kpoints.automatic_density_by_vol(structure, density, force_gamma=True)


@pytest.mark.parametrize("structure", [SI, NIO], ids=["Si", "NiO"])
def test_uniform_kpoint_densities(structure):
    # From r2SCAN spec PR 7 the DOS's relaxations are the r2SCAN standard's
    # (KSPACING, no KPOINTS file); the PBE relaxations keep the 64 mesh.
    pre_relax, relax, static, dos = stages(structure, desired_output_workflow_spec("electronic_dos"))
    assert pre_relax["input_set"].kpoints is None and relax["input_set"].kpoints is None
    first_pass, final_pass, _, _ = stages(structure, pbe_dos_chain())
    for preview in (first_pass, final_pass, static):
        kpoints = preview["input_set"].kpoints
        assert kpoints.style == Kpoints.supported_modes.Gamma
        assert kpoints.kpts == _gamma_mesh(structure, 64).kpts
    assert dos["input_set"].kpoints.kpts == _gamma_mesh(structure, 100).kpts

    _, pbe_dos = stages(structure, custom(StageSpec(StageType.STATIC, Theory.PBE), StageSpec(StageType.DOS, Theory.PBE)))
    assert pbe_dos["input_set"].kpoints.kpts == _gamma_mesh(structure, 100).kpts


def test_band_structure_paths():
    path_40 = HighSymmKpath(SI).get_kpoints(line_density=40, coords_are_cartesian=False)[0]

    _, pbe_band = stages(
        SI, custom(StageSpec(StageType.STATIC, Theory.PBE), StageSpec(StageType.BAND_STRUCTURE, Theory.PBE))
    )
    assert pbe_band["input_set"].kpoints.num_kpts == len(path_40)

    _, _, _, hse_band = stages(SI, desired_output_workflow_spec("electronic_band_structure"))
    kpoints = hse_band["input_set"].kpoints
    zero_weight = [w for w in kpoints.kpts_weights if w == 0]
    assert len(zero_weight) == len(path_40)
    generator = build_band_structure_input_set_generator(SI, theory=Theory.HSE06)
    assert generator.reciprocal_density == 64
    assert generator.line_density == 40


# --- 5. POTCARs -----------------------------------------------------------------------------------


def base_dos_chain():
    """The Custom PBEsol DOS chain (decision D1, r2SCAN spec section 13)."""

    from backend.calculations.geometry_relaxation import protocol_relaxation_stages

    return custom(*protocol_relaxation_stages(Theory.PBESOL), StageSpec(StageType.STATIC, Theory.PBESOL),
                  StageSpec(StageType.DOS, Theory.PBESOL))


def test_potcars_follow_the_pinned_atomate2_mapping_with_pbe_64():
    from atomate2.vasp.sets.base import _BASE_VASP_SET

    # Records only since r2SCAN spec section 13 (A1): a PBE chain is refused for new
    # calculations, and its preview (a record's) keeps atomate2's mapping.
    # A Custom PBE DOS or band structure chain keeps atomate2's mapping (r2SCAN
    # spec PR 7: one table per calculation; until then the HSE06 DOS's first PBE
    # relaxation, now MP24's; v1.11.0 checked Energy only, PR 4 the then-PBE
    # phase-diagram static, which is MP24's r2SCAN static from spec PR 5).
    for structure, expected in ((NIO, {"Ni": "Ni", "O": "O"}), (TIO2, {"Ti": "Ti_sv", "O": "O"})):
        preview = stages(structure, pbe_dos_chain())[0]
        input_set = preview["input_set"]
        mapping = dict(zip(input_set.poscar.site_symbols, str(input_set.potcar).split()))
        assert mapping == expected
        assert mapping == {element: _BASE_VASP_SET["POTCAR"][element] for element in mapping}
    assert build_route(NIO, workflow="custom", workflow_spec=pbe_dos_chain()).status_code == 400
    # A new Custom PBEsol chain uses MP24's mapping (v2.0.0's PBE chain built Ni, O).
    potcar = build_route(NIO, workflow="custom", workflow_spec=base_dos_chain()).context["submission_spec"]["potcar"]
    assert potcar["functional"] == "PBE_64"
    assert potcar["symbols"] == ["Ni_pv", "O"]


def test_r2scan_standard_potcars_are_the_mp24_mapping_on_pbe_64():
    from pymatgen.io.vasp.sets import MP24RelaxSet

    mp24 = MP24RelaxSet().CONFIG["POTCAR"]
    # The phase-diagram static is MP24's r2SCAN static from spec PR 5 (PR 4: atomate2's PBE mapping).
    for output in ("energy_only", "phase_diagram_static"):
        for structure, expected in ((NIO, {"Ni": "Ni_pv", "O": "O"}), (TIO2, {"Ti": "Ti_pv", "O": "O"})):
            (preview,) = stages(structure, desired_output_workflow_spec(output))
            input_set = preview["input_set"]
            mapping = dict(zip(input_set.poscar.site_symbols, str(input_set.potcar).split()))
            assert mapping == expected, output
            assert mapping == {element: mp24[element] for element in mapping}
        potcar = build_route(NIO, workflow=output).context["submission_spec"]["potcar"]
        assert potcar["functional"] == "PBE_64"
        assert potcar["symbols"] == ["Ni_pv", "O"]


# --- 6. Starting magnetic moments -----------------------------------------------------------------


def test_spin_polarised_stages_start_from_the_pinned_default_moments():
    (static,) = stages(
        NIO, resolve_default_treatments(NIO, desired_output_workflow_spec("energy_only"), desired_output="energy_only").resolved_workflow
    )
    incar = static["input_set"].incar
    assert incar["ISPIN"] == 2
    assert dict(zip(static["input_set"].poscar.site_symbols, incar["MAGMOM"])) == {"Ni": 5.0, "O": 0.6}


# --- 7-8. Chaining and unsuccessful stages ---------------------------------------------------------


def test_supported_analysis_stage_precursors():
    from backend.calculations.registry import CalculationValidationError, validate_workflow_spec

    supported = {
        (StageType.DOS, Theory.PBE): {Theory.PBE},
        (StageType.BAND_STRUCTURE, Theory.PBE): {Theory.PBE},
        (StageType.DOS, Theory.HSE06): {Theory.PBE, Theory.HSE06},
        (StageType.BAND_STRUCTURE, Theory.HSE06): {Theory.HSE06},
    }
    for (stage_type, theory), precursors in supported.items():
        for precursor in (Theory.PBE, Theory.HSE06):
            workflow = custom(StageSpec(StageType.STATIC, precursor), StageSpec(stage_type, theory))
            if precursor in precursors:
                validate_workflow_spec(workflow)
            else:
                with pytest.raises(CalculationValidationError):
                    validate_workflow_spec(workflow)


def test_analysis_stages_size_nbands_from_the_previous_stage():
    for theory in (Theory.PBE, Theory.HSE06):
        assert build_dos_input_set_generator(SI, theory=theory).nbands_factor == 1.2
        assert build_band_structure_input_set_generator(SI, theory=theory).nbands_factor == 1.2


@pytest.mark.parametrize(
    "desired_output", ["energy_only", "relaxed_structure", "electronic_dos", "electronic_band_structure"]
)
def test_every_stage_fails_the_workflow_when_unsuccessful(desired_output):
    _, jobs = runtime_jobs(build_route(NIO, workflow=desired_output).context["submission_spec"])
    assert all(job_maker(job).stop_children_kwargs == {"handle_unsuccessful": "error"} for job in jobs)
