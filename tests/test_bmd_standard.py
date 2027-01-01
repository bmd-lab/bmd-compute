"""The declared BMD standard (``backend.calculations.bmd_standard``).

* D5 (v2.0.0): every stage runs at the common settings, ENCUT 680 eV, ENAUG
  1360 eV and LORBIT 11 (Lee Burton, 28 Dec 2026). v1.11.0's D5 was the
  Static Energy cutoff, ``max(620 eV, plane_wave_cutoff/1)`` (19 Dec 2026).
* D7: the Static Energy keeps the tetrahedron method; a mesh with fewer than
  4 k-points gets ISMEAR 0 from BMD's own rule, never from pymatgen.
* D8: the values BMD inherits from atomate2/pymatgen are declared, and the
  generated INCAR/KPOINTS of representative systems are pinned in a golden
  file, so an upstream change fails here instead of changing calculations.
* D10: one ``BMD_STANDARD_VERSION`` carried by every plan record.
* Guard tests of the audit's section 3: (i) the search ranking INCAR is the
  BMD Static minus documented differences, (iii) the phase-diagram static is
  the Energy only static minus DFT-D3 (both MP24's r2SCAN static from r2SCAN
  spec PR 5), (v) no consumer module repeats a literal the standard owns.

Golden history: r2SCAN spec PR 7 regenerated it after the density of states
and band structure Desired Outputs moved their geometry from the PBE double
relaxation to the r2SCAN standard (MP24 pre-relax and relax, MP24 POTCARs);
their HSE06 stages are unchanged. v1.11.0 pins the PBE relaxations.

Regenerate the golden file (only after reviewing why it changed) with
``BMD_REGENERATE_STANDARD_GOLDEN=1 python -m pytest tests/test_bmd_standard.py``.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import warnings
from pathlib import Path

import pytest
from conftest import synthetic_enmax_metadata, use_enmax_metadata
from pymatgen.core import Lattice, Structure

from backend.calculations import bmd_standard
from backend.calculations.bmd_standard import (
    BMD_STANDARD_ID,
    BMD_STANDARD_VERSION,
    COMMON_INCAR,
    INHERITED_DEFAULTS,
    standard_record,
)
from backend.calculations.geometry_relaxation import (
    freeze_potcar_records,
    stage_potcar_record,
    without_relaxation_options,
)
from backend.calculations.models import Modifier, StageSpec, StageType, Theory, WorkflowSpec
from backend.generated_inputs import generated_input_stage_previews

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).parent / "fixtures" / "bmd_standard" / "generated_inputs.json"
REGENERATE = os.environ.get("BMD_REGENERATE_STANDARD_GOLDEN") == "1"

# SYNTHETIC ENMAX values (eV) for the golden systems, as the structure-search
# goldens use (Si 245.345, Li_sv 499.034, O 400.0); every other POTCAR is
# conftest's synthetic 400 eV. Since the common settings (28 Dec 2026) they
# enter only the POTCAR records, not the cutoff (v1.11.0: Li_sv gave 650 eV).
ENMAX = {"Si": 245.345, "Li_sv": 499.034, "O": 400.0}

SI = Structure(Lattice([[0, 2.715, 2.715], [2.715, 0, 2.715], [2.715, 2.715, 0]]), ["Si", "Si"],
               [[0, 0, 0], [0.25, 0.25, 0.25]])
LI2O = Structure(Lattice([[0, 2.305, 2.305], [2.305, 0, 2.305], [2.305, 2.305, 0]]), ["O", "Li", "Li"],
                 [[0, 0, 0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]])
AU = Structure(Lattice([[0, 2.04, 2.04], [2.04, 0, 2.04], [2.04, 2.04, 0]]), ["Au"], [[0, 0, 0]])
FE2O3 = Structure(Lattice([[5.04, 0, 0], [-2.52, 4.3648, 0], [0, 0, 13.75]]), ["Fe", "Fe", "O", "O", "O"],
                  [[0, 0, 0.355], [0, 0, 0.645], [0.305, 0, 0.25], [0, 0.305, 0.25], [0.695, 0.695, 0.25]])
# A molecule in a 60 A box: the static k-point rule gives a single k-point.
N2_BOX = Structure(Lattice.cubic(60.0), ["N", "N"], [[0, 0, 0], [0.0183, 0, 0]])

SYSTEMS = {"Si": SI, "Li2O": LI2O, "Au": AU, "Fe2O3": FE2O3, "N2_box": N2_BOX}
OUTPUTS = ("energy_only", "phase_diagram_static", "relaxed_energy", "electronic_dos",
           "electronic_band_structure", "phonons")
CUSTOM = {
    # PBEsol from r2SCAN spec section 13 (v3.0.0); the keys were custom_*_then_pbe_dos (PBE) in v2.0.0.
    "custom_static_then_pbesol_dos": WorkflowSpec([StageSpec(StageType.STATIC, Theory.PBESOL),
                                                  StageSpec(StageType.DOS, Theory.PBESOL)]),
    # D1 (r2SCAN spec PR 4): a Custom semi-local static only as a DOS precursor.
    "custom_static_gamma_only_then_pbesol_dos": WorkflowSpec([
        StageSpec(StageType.STATIC, Theory.PBESOL, {Modifier.GAMMA_ONLY}),
        StageSpec(StageType.DOS, Theory.PBESOL, {Modifier.GAMMA_ONLY}),
    ]),
}
# Combinations BMD refuses (phonons of SOC / spin / +U materials) or that a
# molecule in a box does not need for this guard.
SKIPPED = {("Au", "phonons"), ("Fe2O3", "phonons"), ("N2_box", "relaxed_energy"), ("N2_box", "electronic_dos"),
           ("N2_box", "electronic_band_structure"), ("N2_box", "phonons")}


@pytest.fixture
def enmax(monkeypatch, tmp_path):
    use_enmax_metadata(monkeypatch, tmp_path / "enmax.json", synthetic_enmax_metadata(ENMAX))


def _resolve(structure, output=None, workflow=None):
    import main

    if output is not None:
        resolved, _ = main.resolve_workflow_for_structure(structure, None, workflow=output)
    else:
        resolved, _ = main.resolve_workflow_for_structure(structure, workflow)
    return resolved


def _plain(value):
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() and abs(value) >= 1 else value
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return str(value)


def _normalised_kpoints(text):
    """KPOINTS text with every number rounded to 8 decimals (line-mode paths
    carry platform-dependent floating-point noise such as 3e-33)."""

    def token(word):
        try:
            value = float(word)
        except ValueError:
            return word
        if word.lstrip("-").isdigit():
            return word
        rounded = round(value, 8)
        return repr(0.0 if rounded == 0 else rounded)

    return "\n".join(" ".join(token(word) for word in line.split()) for line in text.splitlines())


def _stage_inputs(structure, workflow):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        previews = generated_input_stage_previews(structure, workflow)
    return [
        {
            "stage": preview["label"],
            "incar": {key: _plain(value) for key, value in sorted(dict(preview["input_set"].incar).items())},
            "kpoints": _normalised_kpoints(str(preview["input_set"].kpoints)),
        }
        for preview in previews
    ]


def _generated_cases():
    cases = {}
    for name, structure in SYSTEMS.items():
        for output in OUTPUTS:
            if (name, output) not in SKIPPED:
                cases[f"{name}/{output}"] = _stage_inputs(structure, _resolve(structure, output))
        for label, workflow in CUSTOM.items():
            cases[f"{name}/{label}"] = _stage_inputs(structure, _resolve(structure, workflow=workflow))
    return cases


def _incar(case, stage_label):
    matches = [stage["incar"] for stage in case if stage["stage"] == stage_label]
    assert matches, stage_label
    return matches[-1]


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    monkeypatch = pytest.MonkeyPatch()
    try:
        use_enmax_metadata(monkeypatch, tmp_path_factory.mktemp("enmax") / "enmax.json",
                           synthetic_enmax_metadata(ENMAX))
        return _generated_cases()
    finally:
        monkeypatch.undo()


# --------------------------------------------------------------- D8: golden guard


def test_generated_inputs_match_the_golden_file(generated):
    """Fails when atomate2/pymatgen (or BMD) changes any generated INCAR/KPOINTS."""

    if REGENERATE:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        with GOLDEN.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(generated, indent=1, sort_keys=True) + "\n")
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert sorted(generated) == sorted(golden)
    for case in golden:
        assert len(generated[case]) == len(golden[case]), case
        for produced, expected in zip(generated[case], golden[case]):
            assert produced["stage"] == expected["stage"], case
            assert produced["incar"] == expected["incar"], (case, produced["stage"])
            assert produced["kpoints"] == expected["kpoints"], (case, produced["stage"])


def test_declared_upstream_versions_are_the_pinned_runtime():
    pins = dict(
        line.strip().split("==", 1)
        for line in (ROOT / "constraints" / "scientific-runtime.txt").read_text(encoding="utf-8").splitlines()
        if "==" in line and not line.lstrip().startswith("#")
    )
    for package, version in bmd_standard.UPSTREAM.items():
        assert pins[package] == version, package


def test_inherited_defaults_are_the_upstream_values():
    from atomate2.vasp.jobs.phonons import PhononDisplacementMaker
    from atomate2.vasp.sets.base import _BASE_VASP_SET
    from atomate2.vasp.sets.core import NonSCFSetGenerator

    assert _BASE_VASP_SET["INCAR"]["NELM"] == bmd_standard.inherited_default("NELM")
    assert _BASE_VASP_SET["KPOINTS"]["reciprocal_density"] == bmd_standard.inherited_default(
        "relaxation_reciprocal_density"
    )
    assert NonSCFSetGenerator().reciprocal_density == bmd_standard.inherited_default("pbe_dos_reciprocal_density")
    assert PhononDisplacementMaker().input_set_generator.user_incar_settings["EDIFF"] == (
        bmd_standard.inherited_default("phonon_force_EDIFF")
    )
    from pymatgen.io.vasp.sets import MP24RelaxSet, MP24StaticSet

    for generator in (MP24RelaxSet(), MP24StaticSet()):
        incar = generator.config_dict["INCAR"]
        assert incar["ENCUT"] == bmd_standard.inherited_default("mp24_encut_ev")
        assert incar["KSPACING"] == bmd_standard.inherited_default("mp24_kspacing_without_gap")
    assert MP24RelaxSet().config_dict["INCAR"]["EDIFFG"] == bmd_standard.inherited_default("mp24_relax_EDIFFG")
    for entry in INHERITED_DEFAULTS.values():
        assert entry["source"] and entry["applies_to"]


def test_generated_inputs_carry_the_declared_inherited_values(generated):
    from pymatgen.io.vasp import Kpoints

    for case in generated.values():
        for stage in case:
            assert stage["incar"]["NELM"] == bmd_standard.inherited_default("NELM")
    assert _incar(generated["Si/phonons"], "Phonon Force Calculations")["EDIFF"] == (
        bmd_standard.inherited_default("phonon_force_EDIFF")
    )
    # The PBE relaxation of the phonon exception (Relaxed Energy is the r2SCAN
    # standard from v2.0.0, r2SCAN spec PR 4, and uses KSPACING).
    relax = generated["Si/phonons"][0]
    expected = Kpoints.automatic_density_by_vol(SI, bmd_standard.inherited_default("relaxation_reciprocal_density"))
    assert relax["kpoints"].splitlines()[3].split() == [str(n) for n in expected.kpts[0]]  # integers kept
    dos = generated["Si/custom_static_then_pbesol_dos"][1]
    expected = Kpoints.automatic_density_by_vol(SI, bmd_standard.inherited_default("pbe_dos_reciprocal_density"))
    assert dos["kpoints"].splitlines()[3].split() == [str(n) for n in expected.kpts[0]]
    # The r2SCAN standard (version 3): MP24's values, set by atomate2/pymatgen.
    for name in ("Si", "Li2O", "Au", "Fe2O3"):
        stages = generated[f"{name}/relaxed_energy"]
        assert len(stages) == 3, name
        for stage in stages:
            assert stage["incar"]["ENCUT"] == bmd_standard.inherited_default("mp24_encut_ev"), name
        # The previews have no previous job, so every job shows the 0.22 mesh.
        assert stages[0]["incar"]["KSPACING"] == bmd_standard.inherited_default("mp24_kspacing_without_gap")
        for stage in stages[:2]:
            assert stage["incar"]["EDIFFG"] == bmd_standard.inherited_default("mp24_relax_EDIFFG"), name


# -------------------------------------------------- common settings (D5)
#
# v2.0.0 (Lee Burton, 28 Dec 2026: "i want the vasp settings to be consistent
# across all bmd functions"): ENCUT 680 eV, ENAUG 1360 eV and LORBIT 11 on
# every stage. They replace D5, the Static Energy cutoff rule of v1.11.0
# (feb3628): max(620 eV, plane_wave_cutoff/1, the relaxation's cutoff), which
# these tests checked as test_static_energy_cutoff_rule,
# test_standalone_static_runs_at_its_own_plane_wave_cutoff (650 eV for a Li2O
# Custom static), test_pbe_dos_keeps_the_cutoff_of_the_static_it_restarts_from
# (650 eV), test_static_after_a_relaxation_is_unchanged (800 eV) and
# test_a_static_recorded_without_the_rule_keeps_the_flat_floor (620 eV).


def test_the_common_settings_are_mp24s():
    from backend.calculations import r2scan_standard

    assert dict(COMMON_INCAR) == {"ENCUT": 680, "ENAUG": 1360, "LORBIT": 11}
    assert COMMON_INCAR["ENCUT"] == r2scan_standard.ENCUT_EV
    rule = bmd_standard.common_settings_record()
    assert (rule["id"], rule["version"], rule["incar"]) == ("bmd_compute.common_vasp_settings", 1, dict(COMMON_INCAR))
    assert rule["lab_decision"]["date"] == "2026-12-28"


def test_every_generated_stage_runs_at_the_common_settings(generated):
    for name, stages in generated.items():
        for stage in stages:
            incar = stage["incar"]
            assert {key: incar.get(key) for key in COMMON_INCAR} == dict(COMMON_INCAR), (name, stage.get("label"))


def test_pbe_dos_restarts_at_the_cutoff_of_its_static(generated):
    static, dos = generated["Li2O/custom_static_then_pbesol_dos"]
    assert dos["incar"]["ICHARG"] == 11
    assert static["incar"]["ENCUT"] == dos["incar"]["ENCUT"] == 680


def test_every_static_stage_is_planned_with_a_potcar_record(enmax):
    # A Custom PBEsol Static Energy (PBE until v3.0.0; r2SCAN spec PR 4: the r2SCAN standard's static
    # carries no record). PR 5: the phase-diagram static is that r2SCAN static
    # too, so the PBE static is a Custom one (v1.11.0: Energy only; PR 4: the
    # phase-diagram static; the record carried ENCUT 650 for Li2O).
    workflow = _resolve(LI2O, workflow=WorkflowSpec([StageSpec(StageType.STATIC, Theory.PBESOL)]))
    record = stage_potcar_record(workflow.stages[0])
    assert record is not None and "ENCUT" not in record
    assert {row["symbol"] for row in record["potcars"]} == {"Li_sv", "O"}
    for output in ("energy_only", "phase_diagram_static"):
        assert stage_potcar_record(_resolve(LI2O, output).stages[0]) is None, output


def test_a_static_recorded_without_a_record_previews_at_the_common_settings(enmax):
    # v1.11.0: 620 eV, the flat floor of plans recorded before D5.
    recorded = WorkflowSpec([StageSpec(StageType.STATIC, Theory.PBE)])
    assert stage_potcar_record(recorded.stages[0]) is None
    stages = _stage_inputs(LI2O, recorded)
    assert stages[0]["incar"]["ENCUT"] == 680 and stages[0]["incar"]["ENAUG"] == 1360


def test_freezing_resolves_static_records_for_the_static_potcars(enmax):
    workflow = freeze_potcar_records(
        LI2O, WorkflowSpec([StageSpec(StageType.STATIC, Theory.PBESOL)]), potcar_functional="PBE_64"
    )
    # v1.11.0: the record's ENCUT, 650 eV.
    assert sorted(row["symbol"] for row in stage_potcar_record(workflow.stages[0])["potcars"]) == ["Li_sv", "O"]
    assert without_relaxation_options(workflow) is not None


# ------------------------------------------------------- D7: static smearing


def test_static_smearing_rule():
    assert bmd_standard.STATIC_ISMEAR == -5
    assert bmd_standard.static_smearing_for_mesh(-5, 27) == {}
    assert bmd_standard.static_smearing_for_mesh(-5, 4) == {}
    assert bmd_standard.static_smearing_for_mesh(-5, 3) == {"ISMEAR": 0}
    assert bmd_standard.static_smearing_for_mesh(-5, 1) == {"ISMEAR": 0}
    assert bmd_standard.static_smearing_for_mesh(0, 1) == {}
    assert bmd_standard.static_smearing_for_mesh(-5, None) == {}


def test_tetrahedron_is_kept_on_every_mesh_with_four_kpoints(generated):
    for name in ("Si", "Li2O", "Au", "Fe2O3"):
        for output in ("energy_only", "phase_diagram_static", "relaxed_energy"):
            incar = _incar(generated[f"{name}/{output}"], "Static Energy")
            assert (incar["ISMEAR"], incar["SIGMA"]) == (-5, 0.05), (name, output)


@pytest.mark.parametrize("modifiers", [frozenset(), frozenset({Modifier.GAMMA_ONLY})], ids=["box", "gamma-only"])
def test_small_meshes_get_gaussian_smearing_from_bmd_not_pymatgen(modifiers):
    from pymatgen.io.vasp.sets import BadInputSetWarning

    from backend.workflows import build_static_input_set_generator

    structure = N2_BOX if not modifiers else SI
    generator = build_static_input_set_generator(structure, modifiers=modifiers)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        input_set = generator.get_input_set(structure, potcar_spec=True)
    assert tuple(input_set.kpoints.kpts[0]) == (1, 1, 1)
    assert (input_set.incar["ISMEAR"], input_set.incar["SIGMA"]) == (0, 0.05)
    assert not [w for w in caught if issubclass(w.category, BadInputSetWarning) and "tetrahedron" in str(w.message)]
    # The stage's own request is unchanged: the rule is applied per mesh.
    assert generator.user_incar_settings["ISMEAR"] == -5


@pytest.mark.parametrize("modifiers", [frozenset(), frozenset({Modifier.GAMMA_ONLY})], ids=["box", "gamma-only"])
def test_pbe_dos_small_meshes_get_gaussian_smearing_from_bmd_not_pymatgen(modifiers):
    # static_smearing/2: the PBE DOS keeps the static's tetrahedron method and
    # BMD, not pymatgen's too-few-k-points fallback, sets ISMEAR = 0 below 4 k-points.
    from pymatgen.io.vasp.sets import BadInputSetWarning

    from backend.calculations import dos_smearing
    from backend.workflows import build_dos_input_set_generator

    structure = N2_BOX if not modifiers else SI
    generator = build_dos_input_set_generator(structure, modifiers=modifiers)
    assert type(generator).__name__ == dos_smearing.GENERATOR_CLASS_NAME
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        input_set = generator.get_input_set(structure, potcar_spec=True)
    assert tuple(input_set.kpoints.kpts[0]) == (1, 1, 1)
    assert (input_set.incar["ISMEAR"], input_set.incar["SIGMA"]) == (0, 0.05)
    assert not [w for w in caught if issubclass(w.category, BadInputSetWarning) and "tetrahedron" in str(w.message)]
    assert generator.user_incar_settings["ISMEAR"] == -5


def test_pbe_dos_keeps_the_tetrahedron_method_on_larger_meshes():
    from backend.workflows import build_dos_input_set_generator

    generator = build_dos_input_set_generator(SI)
    input_set = generator.get_input_set(SI, potcar_spec=True)
    assert math.prod(input_set.kpoints.kpts[0]) >= bmd_standard.TETRAHEDRON_MINIMUM_KPOINTS
    assert (input_set.incar["ISMEAR"], input_set.incar["SIGMA"]) == (-5, 0.05)


def test_pbe_dos_generator_round_trips_through_serialisation():
    import json

    from monty.json import MontyDecoder

    from backend.calculations import dos_smearing
    from backend.workflows import build_dos_input_set_generator

    document = json.loads(json.dumps(build_dos_input_set_generator(SI).as_dict()))
    assert document["@module"] == "backend.calculations.dos_smearing"
    restored = MontyDecoder().process_decoded(document)
    assert type(restored).__name__ == dos_smearing.GENERATOR_CLASS_NAME


def test_hse_dos_is_not_given_the_pbe_dos_generator():
    from backend.calculations import dos_smearing
    from backend.workflows import build_dos_input_set_generator

    generator = build_dos_input_set_generator(SI, theory=Theory.HSE06)
    assert type(generator).__name__ != dos_smearing.GENERATOR_CLASS_NAME


# --------------------------------------------------------------- D10: records


def test_standard_record():
    record = standard_record()
    assert record["id"] == BMD_STANDARD_ID and record["version"] == BMD_STANDARD_VERSION
    rules = record["sub_rules"]
    # v1.11.0 also listed static_energy_cutoff/1 and plane_wave_cutoff/1;
    # v2.0.0 replaced both by common_vasp_settings/1.
    assert rules["common_vasp_settings"] == {"id": "bmd_compute.common_vasp_settings", "version": 1}
    assert "static_energy_cutoff" not in rules and "plane_wave_cutoff" not in rules
    assert rules["static_smearing"] == {"id": "bmd_compute.static_smearing", "version": 2}
    assert rules["static_kpoints"] == {"id": "bmd_compute.static_kpoints", "version": 1}
    assert {"method_considerations", "dft_u", "geometry_relaxation", "custodian",
            "hse_band_sigma", "phase_diagram_static"} <= set(rules)
    assert set(record["separately_versioned"]) == {
        "structure_search_incar", "structure_search_admission",
        "structure_search_finalist_selection", "phonon_workflow",
    }
    json.dumps(bmd_standard.standard_payload())


def test_method_considerations_version_is_the_policy_module_version():
    from backend.calculations import method_considerations

    assert bmd_standard.METHOD_CONSIDERATIONS_POLICY_VERSION == method_considerations.POLICY_VERSION
    assert standard_record()["sub_rules"]["method_considerations"]["version"] == method_considerations.POLICY_VERSION


def test_every_plan_record_carries_the_standard():
    from backend.calculations.capabilities import protocol_descriptions
    from backend.provenance import _bmd_standard_record
    from compute_api.plan_digest import policy_versions

    assert policy_versions()["bmd_standard"] == standard_record()
    assert _bmd_standard_record() == standard_record()
    assert protocol_descriptions()["bmd_standard"]["version"] == BMD_STANDARD_VERSION


def test_search_plans_keep_their_own_versioned_record():
    # Structure searches keep their own, separately versioned INCAR record: the
    # standard's version is not added to it. (Up to v1.11.0, feb3628, this test
    # also pinned INCAR policy 5; policy 6, USPEX PR D, runs the MP24 jobs and
    # records the r2SCAN standard's protocol payload instead.)
    from backend.calculations import r2scan_standard
    from backend.structure_search import incar_policy

    source = (ROOT / "backend" / "structure_search" / "incar_policy.py").read_text(encoding="utf-8")
    assert "BMD_STANDARD_VERSION" not in source
    assert incar_policy.INCAR_POLICY_VERSION == 6
    record = incar_policy.incar_policy_record(incar_policy.search_cutoff_record(["Si"]))
    assert record["standard"] == r2scan_standard.protocol_payload()


# ------------------------------------------------- audit section 3 guard tests


def test_guard_i_search_ranking_is_the_bmd_static_minus_documented_differences(generated, enmax):
    # INCAR policy 6 (USPEX PR D): the ranking step is MP24's r2SCAN static, the
    # same job as an ordinary Energy only, minus the output-only flags (Q-D3)
    # and the per-candidate and parallel tags. (Up to v1.11.0, feb3628, it was
    # compared with BMD's PBE Static from incar_policy.bmd_stage_settings.)
    from backend.structure_search import incar_policy

    documented = (
        set(incar_policy.OUTPUT_ONLY_STATIC_KEYS)
        | incar_policy.PER_CANDIDATE_KEYS
        | {"NCORE", "KPAR", "LWAVE", "LCHARG"}
    )
    for name, elements, counts in (("Si", ["Si"], (1,)), ("Li2O", ["Li", "O"], (2, 1))):
        static = _incar(generated[f"{name}/energy_only"], "Static Energy")
        record = incar_policy.search_cutoff_record(elements)
        ranking = incar_policy.incar_ladder(record, counts=counts)[4].settings
        for key in set(static) - documented:
            assert _plain(ranking.get(key)) == _plain(static[key]), (name, key)
        for key in set(ranking) - documented:
            assert key in static, (name, key)
        assert ranking["ENCUT"] == 680


def test_guard_iii_phase_diagram_static_is_energy_only_minus_dispersion(generated, enmax):
    # r2SCAN spec PR 5: both are MP24's r2SCAN static (MP24StaticMaker), so the
    # comparison is with Energy only itself again, as in v1.11.0 (PR 4: with
    # v1.11.0's PBE Energy only shape, while Energy only was already r2SCAN).
    reference = {name: _incar(generated[f"{name}/energy_only"], "Static Energy") for name in SYSTEMS}
    for name in ("Si", "Li2O", "Au", "Fe2O3", "N2_box"):
        energy_only = reference[name]
        phase_diagram = _incar(generated[f"{name}/phase_diagram_static"], "Static Energy")
        dispersion = {key for key in set(energy_only) | set(phase_diagram) if key == "IVDW" or key.startswith("VDW_")}
        for key in (set(energy_only) | set(phase_diagram)) - dispersion:
            assert energy_only.get(key) == phase_diagram.get(key), (name, key)
        assert "IVDW" not in phase_diagram
    # SOC statics (Au) start from identical moments.
    assert reference["Au"].get("MAGMOM") == _incar(
        generated["Au/phase_diagram_static"], "Static Energy"
    ).get("MAGMOM")


# v1.11.0 owned 620 (the Static Energy ENCUT floor); v2.0.0 owns the common
# ENAUG. (680 is also r2scan_standard.ENCUT_EV, MP24's value recorded for
# the reader; test_the_common_settings_are_mp24s keeps the two equal.)
_OWNED_INT_LITERALS = {COMMON_INCAR["ENAUG"]: "the common ENAUG"}
_OWNED_INCAR_KEYS = {"NELM", "ENAUG"}


def _backend_modules():
    for path in sorted((ROOT / "backend").rglob("*.py")):
        if path.name != "bmd_standard.py":
            yield path


def test_guard_v_no_consumer_repeats_a_literal_the_standard_owns():
    offenders = []
    for path in _backend_modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and type(node.value) is int and node.value in _OWNED_INT_LITERALS:
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.value}")
            if isinstance(node, ast.Dict):
                for key in node.keys:
                    if isinstance(key, ast.Constant) and key.value in _OWNED_INCAR_KEYS:
                        offenders.append(f"{path.relative_to(ROOT)}:{key.lineno} {key.value!r}")
    assert not offenders, offenders


def test_guard_v_static_tetrahedron_comes_from_the_standard():
    source = (ROOT / "backend" / "calculations" / "vasp_stage_definitions.py").read_text(encoding="utf-8")
    assert not re.search(r'"ISMEAR":\s*-5', source)
    assert not re.search(r"ENCUT_STATIC_\w+_DEFAULT\s*=\s*\d", source)
