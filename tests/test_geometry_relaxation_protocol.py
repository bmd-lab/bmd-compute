"""BMD Standard Geometry Relaxation Protocol v2 (``bmd_compute.geometry_relaxation/2``),
the POTCAR identity record and the BMD standard's common settings on every stage.

Every test plans against SYNTHETIC POTCAR ENMAX metadata (see ``conftest``);
no value here is a production ENMAX.
"""

from __future__ import annotations

import json
import warnings
from types import SimpleNamespace

import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp import Poscar

import main
import test_automatic_soc as soc_cases
import test_input_reference_contract as reference_cases
from backend.calculations import geometry_relaxation as gr
from backend.calculations.custodian_policy import LARGE_SIGMA_HANDLER
from backend.calculations.models import Modifier, StageSpec, StageType, Theory, WorkflowSpec
from backend.calculations.registry import (
    CalculationValidationError,
    canonical_custom_workflow_spec,
    desired_output_workflow_spec,
    validate_user_workflow_spec,
    validate_workflow_spec,
    workflow_stage_directories,
)
from backend.parser import parse_structure
from backend.remote_result_parser import (
    GEOMETRY_RELAXATION_VASPRUN_KEY,
    _geometry_relaxation_payload,
    geometry_relaxation_diagnostic,
)
from backend.results import results_location_from_submission_spec
from backend.workflows import build_atomate2_flow_for_workflow_spec
from compute_api.plan_digest import compute_plan_digest
from compute_api.projection import plan_stage_previews
from conftest import planned, synthetic_enmax_metadata, synthetic_potcar_loader, use_enmax_metadata

SI_POSCAR = reference_cases.SI_POSCAR
NIO_POSCAR = reference_cases.NIO_POSCAR
BI2SE3_POSCAR = soc_cases.BI2SE3_POSCAR
AL_POSCAR = Poscar(
    Structure(Lattice.cubic(4.04), ["Al"] * 4, [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
).get_str()
LI2O_POSCAR = Poscar(
    Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(4.61), ["Li", "O"], [[0.25, 0.25, 0.25], [0, 0, 0]]
    ).get_primitive_structure()
).get_str()
CUMN_POSCAR = Poscar(Structure(Lattice.cubic(2.95), ["Cu", "Mn"], [[0, 0, 0], [0.5, 0.5, 0.5]])).get_str()
# The Desired Outputs whose relaxation is the two-pass protocol, PBEsol since
# r2SCAN spec section 13 (v2.0.0: PBE, the declared PBE exceptions); Relaxed
# Structure and Relaxed Energy relax with the r2SCAN standard (v1.11.0: all
# five were two-pass).
MANAGED_RELAXING_OUTPUTS = (
    # r2SCAN spec PR 7: Electronic DOS and band structure relax with the r2SCAN
    # standard (v1.11.0 and PRs 4-6: this two-pass protocol, in PBE).
    "phonons",
)
R2SCAN_RELAXING_OUTPUTS = ("relaxed_structure", "relaxed_energy", "electronic_dos", "electronic_band_structure")


def _plan(structure=SI_POSCAR, desired_output=None, custom=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return main.plan_calculation_request(
            structure_text=structure,
            fmt="poscar",
            desired_output=desired_output,
            custom_workflow=custom,
        )


def _previews(plan):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return plan_stage_previews(plan)


def _stage(stage_type, theory="pbesol", modifiers=(), options=None):  # base theory (v2.0.0: "pbe")
    return {"stage_type": stage_type, "theory": theory, "modifiers": list(modifiers), "options": options or {}}


def _base_dos_chain(modifiers=()):
    """The Custom PBEsol DOS chain of decision D1: the two-pass PBEsol relaxation, a PBEsol static and a PBEsol DOS.

    Besides Phonons, this is the only plan that reaches the two-pass
    relaxation. r2SCAN spec section 13 (A1, A2) made it PBEsol on the MP24
    POTCAR table (v2.0.0: PBE on atomate2's table, ``potcar_symbol_set``;
    v1.11.0 and PRs 4-6 reached it through the Electronic DOS Desired Output).
    """

    return {"stages": [
        _stage("relax", modifiers=modifiers, options=gr.protocol_option(1)),
        _stage("relax", modifiers=modifiers, options=gr.protocol_option(2)),
        _stage("static", modifiers=modifiers),
        _stage("dos", modifiers=modifiers),
    ]}


def _record(plan, index):
    return plan.submission_spec["flow_spec"]["workflow_spec"]["stages"][index]["options"]["potcar_identity"]


COMMON = {"ENCUT": 680, "ENAUG": 1360, "LORBIT": 11}


def _common(incar):
    return {key: incar.get(key) for key in COMMON}


# ------------------------------------------- stored v1.11.0 cutoff records
#
# v2.0.0 (Lee Burton, 28 Dec 2026: "i want the vasp settings to be consistent
# across all bmd functions") has no species-dependent cutoff: every stage runs
# at ENCUT 680 eV. v1.11.0 (feb3628) tested the rule ENCUT = ceil(1.3 x max
# ENMAX / 50) x 50 here (test_cutoff_is_1p3_times_the_highest_enmax_rounded_up_to_50_ev,
# test_cutoff_arithmetic_refuses_unusable_enmax); the same cases now check that
# stored records of that rule still validate, and only with its arithmetic.


def _v111_record(enmax, encut):
    return {
        "rule": {"id": "bmd_compute.plane_wave_cutoff", "version": 1},
        "functional": "PBE_64",
        "safety_factor": 1.3,
        "increment_ev": 50,
        "potcars": [{"symbol": f"X{i}", "TITEL": "T", "ENMAX": value, "sha256": "0" * 64} for i, value in enumerate(enmax)],
        "max_enmax_ev": max(enmax) if enmax else None,
        "ENCUT": encut,
        "metadata": {},
    }


def _relax_with(options):
    return StageSpec(StageType.RELAX, Theory.PBESOL, options=options)  # v2.0.0: PBE


@pytest.mark.parametrize(
    ("enmax", "encut"),
    [
        ([245.345], 350),  # 318.9 -> 350
        ([400.0], 550),  # 520 -> 550
        ([499.034], 650),  # 648.7 -> 650
        ([500.0], 650),  # exactly 650: no extra increment
        ([250.0], 350),  # 325 -> 350
        ([230.283], 300),  # 299.4 -> 300
        ([1000.0 / 1.3], 1000),  # 1000.0000...: decimal arithmetic, no spurious bump
        ([200.0, 400.0, 245.0], 550),  # the highest ENMAX decides
    ],
)
def test_a_stored_v111_cutoff_record_validates_only_with_its_own_arithmetic(enmax, encut):
    gr.validate_stage_options(_relax_with({"plane_wave_cutoff": _v111_record(enmax, encut)}))
    for wrong in (encut - 50, encut + 50):
        with pytest.raises(CalculationValidationError) as excinfo:
            gr.validate_stage_options(_relax_with({"plane_wave_cutoff": _v111_record(enmax, wrong)}))
        assert excinfo.value.diagnostic["code"] == "potcar_record_invalid"


@pytest.mark.parametrize("bad", [[], [0.0], [-1.0], [float("nan")], [float("inf")]])
def test_a_record_with_unusable_enmax_is_refused(bad):
    for key in ("plane_wave_cutoff", "potcar_identity"):
        record = _v111_record(bad, 350)
        with pytest.raises(CalculationValidationError) as excinfo:
            gr.validate_stage_options(_relax_with({key: record}))
        assert excinfo.value.diagnostic["code"] == "potcar_record_invalid"


def test_a_stored_v111_workflow_with_cutoff_records_still_validates():
    # Its results are read through workflow validation (v1.11.0 records keep
    # their plane_wave_cutoff option; nothing rewrites them).
    record = _v111_record([245.0], 350)
    stages = [
        _stage("relax", options={"geometry_relaxation": {"protocol": gr.PROTOCOL_ID, "version": 1, "pass": 1},
                                 "plane_wave_cutoff": record}),
        _stage("relax", options={"geometry_relaxation": {"protocol": gr.PROTOCOL_ID, "version": 1, "pass": 2},
                                 "plane_wave_cutoff": record}),
        _stage("phonon_forces", options={"plane_wave_cutoff": record}),
    ]
    validate_workflow_spec(WorkflowSpec.from_dict({"stages": stages, "recipe": "phonons"}))
    # A client cannot send one.
    with pytest.raises(CalculationValidationError):
        validate_user_workflow_spec(WorkflowSpec.from_dict({"stages": stages}))
    # One stage never carries both records.
    both = _relax_with({"plane_wave_cutoff": record, "potcar_identity": {**record, "schema": gr.POTCAR_RECORD_SCHEMA}})
    with pytest.raises(CalculationValidationError):
        gr.validate_stage_options(both)


# Representative POTCAR selections of Compute's executable generators, with
# distinct SYNTHETIC ENMAX values so the deciding dataset is visible.
# MP24 symbols since r2SCAN spec section 13 (v2.0.0, atomate2's table: Ni, Bi_d, Cu).
_SELECTION_ENMAX = {"Si": 245.0, "Al": 240.0, "Ni_pv": 368.0, "O": 400.0, "Li_sv": 499.0, "Bi": 105.0, "Se": 212.0,
                    "Cu_pv": 369.0, "Mn_pv": 270.0}


@pytest.mark.parametrize(
    ("poscar", "symbols"),
    [
        (SI_POSCAR, ["Si"]),
        (AL_POSCAR, ["Al"]),
        (NIO_POSCAR, ["Ni_pv", "O"]),
        (LI2O_POSCAR, ["Li_sv", "O"]),
        (BI2SE3_POSCAR, ["Bi", "Se"]),
        (CUMN_POSCAR, ["Cu_pv", "Mn_pv"]),
    ],
    ids=["Si", "Al", "NiO", "Li2O", "Bi2Se3", "CuMn"],
)
def test_the_potcar_record_names_the_potcars_the_executable_generators_select(monkeypatch, tmp_path, poscar, symbols):
    use_enmax_metadata(monkeypatch, tmp_path / "enmax.json", synthetic_enmax_metadata(_SELECTION_ENMAX))
    # BMD standard 3: Relaxed Structure is r2SCAN with no POTCAR record; the
    # two-pass relaxation of the Custom PBEsol DOS chain reads the MP24 table
    # (r2SCAN spec section 13; v2.0.0: PBE on atomate2's table; v1.11.0:
    # relaxed_structure; PRs 4-6: electronic_dos).
    plan = _plan(poscar, custom=_base_dos_chain())
    previews = _previews(plan)
    for index in (0, 1):
        record = _record(plan, index)
        assert [item["symbol"] for item in record["potcars"]] == symbols
        assert str(previews[index]["input_set"].potcar).split() == symbols
        assert [item["ENMAX"] for item in record["potcars"]] == [_SELECTION_ENMAX[symbol] for symbol in symbols]
        assert (record["schema"], record["schema_version"]) == (gr.POTCAR_RECORD_SCHEMA, 1)
        assert record["max_enmax_ev"] == max(_SELECTION_ENMAX[symbol] for symbol in symbols)
        assert record["metadata"]["synthetic"] is True
        # The record decides no setting (v1.11.0: it carried the stage's ENCUT,
        # 300-650 eV by POTCAR); every stage runs at the common settings.
        assert "ENCUT" not in record and "rule" not in record
        assert _common(previews[index]["input_set"].incar) == COMMON
    # The plan's POTCAR record shows the same ENMAX values.
    potcar_stages = plan.submission_spec["potcar"]["stages"]
    assert potcar_stages[0]["recorded_enmax_ev"] == {s: _SELECTION_ENMAX[s] for s in symbols}


# ------------------------------------------------------- metadata safeguards


def test_missing_metadata_fails_planning_clearly(monkeypatch, tmp_path):
    monkeypatch.setattr(gr, "metadata_path", lambda functional, symbol_set=None: tmp_path / "absent.json")
    with pytest.raises(CalculationValidationError) as excinfo:
        # The two-pass relaxation of the Custom PBEsol DOS chain (v2.0.0: PBE; v1.11.0: relaxed_structure; PRs 4-6: electronic_dos).
        _plan(custom=_base_dos_chain())
    assert excinfo.value.diagnostic["code"] == "potcar_enmax_metadata_unavailable"
    # A PBEsol Static Energy with no relaxation before it records its POTCARs too.
    # D1: the Custom PBEsol static precedes a PBEsol DOS (v2.0.0: PBE); from r2SCAN spec PR 5 no
    # Desired Output is a standalone PBE static (v1.11.0: energy_only; PR 4:
    # phase_diagram_static; both now MP24's r2SCAN static).
    with pytest.raises(CalculationValidationError) as excinfo:
        _plan(custom={"stages": [_stage("static"), _stage("dos")]})
    assert excinfo.value.diagnostic["code"] == "potcar_enmax_metadata_unavailable"


def test_a_symbol_missing_from_the_metadata_fails_clearly(monkeypatch, tmp_path):
    metadata = synthetic_enmax_metadata()
    del metadata["potcars"]["O"]
    use_enmax_metadata(monkeypatch, tmp_path / "enmax.json", metadata)
    with pytest.raises(CalculationValidationError) as excinfo:
        # The two-pass relaxation of the Custom PBEsol DOS chain (v2.0.0: PBE; v1.11.0: relaxed_structure; PRs 4-6: electronic_dos).
        _plan(NIO_POSCAR, custom=_base_dos_chain())
    assert excinfo.value.diagnostic["code"] == "potcar_enmax_missing"
    assert excinfo.value.diagnostic["missing_symbols"] == ["O"]


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda m: m.update(schema="other"),
        lambda m: m.update(functional="PBE_54"),
        lambda m: m["potcars"]["Si"].update(ENMAX=-1.0),
        lambda m: m["potcars"]["Si"].update(ENMAX=True),
        lambda m: m["potcars"]["Si"].pop("sha256"),
        lambda m: m["potcars"]["Si"].update(TITEL=""),
    ],
)
def test_inconsistent_metadata_fails_clearly(monkeypatch, tmp_path, corrupt):
    metadata = synthetic_enmax_metadata()
    corrupt(metadata)
    use_enmax_metadata(monkeypatch, tmp_path / "enmax.json", metadata)
    with pytest.raises(CalculationValidationError) as excinfo:
        # The two-pass relaxation of the Custom PBEsol DOS chain (v2.0.0: PBE; v1.11.0: relaxed_structure; PRs 4-6: electronic_dos).
        _plan(custom=_base_dos_chain())
    assert excinfo.value.diagnostic["code"] == "potcar_enmax_metadata_invalid"


def test_a_tampered_potcar_record_is_refused():
    # The two-pass relaxation of the Custom PBEsol DOS chain (v2.0.0: PBE; v1.11.0: relaxed_structure; PRs 4-6: electronic_dos;
    # the tampered value was the record's ENCUT).
    workflow = planned(parse_structure(SI_POSCAR), WorkflowSpec.from_dict(_base_dos_chain()))
    stages = [stage.to_dict() for stage in workflow.stages]
    stages[1]["options"]["potcar_identity"]["max_enmax_ev"] += 1.0
    with pytest.raises(CalculationValidationError) as excinfo:
        validate_workflow_spec(WorkflowSpec.from_dict({"stages": stages}))
    assert excinfo.value.diagnostic["code"] == "potcar_record_invalid"


def test_a_protocol_stage_is_never_built_without_its_potcar_record():
    with pytest.raises(CalculationValidationError) as excinfo:
        # The two-pass relaxation of the Custom PBEsol DOS chain (v2.0.0: PBE; v1.11.0: relaxed_structure; PRs 4-6: electronic_dos).
        build_atomate2_flow_for_workflow_spec(parse_structure(SI_POSCAR), WorkflowSpec.from_dict(_base_dos_chain()))
    assert excinfo.value.diagnostic["code"] == "potcar_record_missing"


def test_metadata_builder_reads_both_library_subdirectories_and_refuses_divergent_copies(tmp_path, monkeypatch):
    import pymatgen.io.vasp.inputs as vasp_inputs

    from backend.calculations import potcar_enmax_metadata as builder

    def write(subdirectory, symbol, enmax, titel=None):
        directory = tmp_path / subdirectory / symbol
        directory.mkdir(parents=True)
        (directory / "POTCAR").write_text(json.dumps({"symbol": symbol, "ENMAX": enmax, "TITEL": titel or f"T {symbol}"}))

    def fake_from_file(path):
        values = json.loads(open(path).read())
        return SimpleNamespace(symbol=values["symbol"], data=open(path).read(),
                               keywords={"TITEL": values["TITEL"], "ENMAX": values["ENMAX"]})

    monkeypatch.setattr(vasp_inputs.PotcarSingle, "from_file", staticmethod(fake_from_file))
    write("POT_PAW_PBE_64", "Si", 245.345)
    write("PBE_64", "Si", 245.345)
    write("PBE_64", "O", 400.0)
    metadata = builder.build_enmax_metadata(tmp_path, symbols=["Si", "O"])
    assert metadata["synthetic"] is False
    assert metadata["potcars"]["Si"]["ENMAX"] == 245.345

    def library_paths(symbol):
        # Relative paths use the host's separator (POSIX on POWER, where the
        # production metadata is generated); compare them separator-independently.
        return sorted(path.replace("\\", "/") for path in metadata["potcars"][symbol]["library_paths"])

    assert library_paths("Si") == ["PBE_64/Si/POTCAR", "POT_PAW_PBE_64/Si/POTCAR"]
    assert library_paths("O") == ["PBE_64/O/POTCAR"]
    assert builder.validate_metadata(metadata, functional="PBE_64") == []

    write("POT_PAW_PBE_64", "O", 401.0)
    with pytest.raises(builder.PotcarMetadataError, match="copies differ"):
        builder.build_enmax_metadata(tmp_path, symbols=["Si", "O"])
    with pytest.raises(builder.PotcarMetadataError, match="no POTCAR"):
        builder.build_enmax_metadata(tmp_path, symbols=["Si", "Li_sv"])


def test_metadata_builder_reads_primary_only_symbols_from_pot_paw_pbe_64(tmp_path, monkeypatch, capsys):
    # On POWER, PBE_64/Bi holds Bi_d (and Eu, Gd likewise): the MP24 symbol Bi
    # must be read from POT_PAW_PBE_64 alone, and the choice is recorded.
    import pymatgen.io.vasp.inputs as vasp_inputs

    from backend.calculations import potcar_enmax_metadata as builder

    def write(subdirectory, folder, symbol, enmax):
        directory = tmp_path / subdirectory / folder
        directory.mkdir(parents=True)
        (directory / "POTCAR").write_text(json.dumps({"symbol": symbol, "ENMAX": enmax, "TITEL": f"PAW_PBE {symbol}"}))

    def fake_from_file(path):
        values = json.loads(open(path).read())
        return SimpleNamespace(symbol=values["symbol"], data=open(path).read(),
                               keywords={"TITEL": values["TITEL"], "ENMAX": values["ENMAX"]})

    monkeypatch.setattr(vasp_inputs.PotcarSingle, "from_file", staticmethod(fake_from_file))
    write("POT_PAW_PBE_64", "Bi", "Bi", 105.037)
    write("PBE_64", "Bi", "Bi_d", 242.839)
    with pytest.raises(builder.PotcarMetadataError, match="holds 'Bi_d'"):
        builder.build_enmax_metadata(tmp_path, symbols=["Bi"])
    metadata = builder.build_enmax_metadata(tmp_path, symbols=["Bi"], primary_only=["Bi"])
    assert metadata["potcars"]["Bi"]["ENMAX"] == 105.037
    assert [path.replace("\\", "/") for path in metadata["potcars"]["Bi"]["library_paths"]] == ["POT_PAW_PBE_64/Bi/POTCAR"]
    assert metadata["source"]["primary_subdirectory_only"] == ["Bi"]

    # The command-line tool writes the JSON alone to --output and the summary to stderr,
    # and records the symbol set it was asked for.
    monkeypatch.setitem(builder.SYMBOL_SETS, "mp24", ("MP24 test selection", lambda: ["Bi"]))
    output = tmp_path / "out.json"
    arguments = ["--psp-dir", str(tmp_path), "--symbol-set", "mp24", "--primary-only", "Bi", "--output", str(output)]
    assert builder.main(arguments) == 0
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["source"]["symbol_selection"] == "MP24 test selection"
    assert written["source"]["symbol_set"] == "mp24"
    assert written["source"]["primary_subdirectory_only"] == ["Bi"]
    captured = capsys.readouterr()
    assert captured.out == "" and "1 POTCAR datasets" in captured.err


def test_the_default_symbol_set_keeps_the_original_file_and_its_shape(tmp_path, monkeypatch):
    # Every plan records the digest of the whole file it read, so the default
    # (PBE) file must not gain datasets or source keys because MP24 exists.
    from backend.calculations import potcar_enmax_metadata as builder

    assert builder.metadata_path("PBE_64").name == "potcar_enmax_PBE_64.json"
    assert builder.metadata_path("PBE_64", "mp24").name == "potcar_enmax_PBE_64_mp24.json"
    assert builder.selectable_symbols() == builder.generator_selectable_symbols()
    assert builder.selectable_symbols("mp24") == builder.mp24_selectable_symbols()
    with pytest.raises(builder.PotcarMetadataError, match="Unknown POTCAR symbol set"):
        builder.selectable_symbols("mp25")


def test_mp24_symbols_are_the_pbe64base_choices():
    from backend.calculations.potcar_enmax_metadata import generator_selectable_symbols, mp24_selectable_symbols

    mp24 = set(mp24_selectable_symbols())
    assert len(mp24) == 97
    assert {"Fe_pv", "Ni_pv", "Cu_pv", "Ti_pv", "V_pv", "Mg_pv", "Be_sv", "Bi", "Dy_h", "Ba_sv_GW", "Xe_GW"} <= mp24
    assert len(mp24 - set(generator_selectable_symbols())) == 26


def test_the_production_mp24_metadata_file_is_the_selected_power_run():
    from backend.calculations.potcar_enmax_metadata import (
        metadata_digest,
        metadata_path,
        mp24_selectable_symbols,
        validate_metadata,
    )

    metadata = json.loads(metadata_path("PBE_64", "mp24").read_text(encoding="utf-8"))
    assert metadata["synthetic"] is False
    assert validate_metadata(metadata, functional="PBE_64") == []
    assert set(metadata["potcars"]) == set(mp24_selectable_symbols())
    source = metadata["source"]
    assert source["library_root"] == "/bmd-db/potcars"
    assert source["symbol_set"] == "mp24"
    assert source["primary_subdirectory_only"] == ["Bi", "Eu", "Gd"]
    assert source["selected_from"]["metadata_digest"] == (
        "sha256:b6aa0f30ccb02667e69016dee281ff08172f15b5cd952817be274f85d2a695af")
    assert source["selected_from"]["datasets"] == 123
    for symbol, entry in metadata["potcars"].items():
        assert set(entry) == {"TITEL", "ENMAX", "sha256", "library_paths"}, symbol
        assert f"POT_PAW_PBE_64/{symbol}/POTCAR" in entry["library_paths"], symbol
        assert entry["TITEL"].startswith("PAW_PBE ") and symbol in entry["TITEL"].split(), symbol
    for symbol in ("Bi", "Eu", "Gd"):
        assert metadata["potcars"][symbol]["library_paths"] == [f"POT_PAW_PBE_64/{symbol}/POTCAR"]
    # The 71 datasets both standards use are identical in both files.
    pbe = json.loads(metadata_path("PBE_64").read_text(encoding="utf-8"))["potcars"]
    shared = set(pbe) & set(metadata["potcars"])
    assert len(shared) == 71
    assert all(pbe[symbol] == metadata["potcars"][symbol] for symbol in shared)
    assert metadata_digest(metadata) == "sha256:fe90f30c3e862bec0535f036cc5db3a1181ad6dfb4a9538f24745c88eff032e8"


def test_the_production_metadata_file_is_not_synthetic_when_present():
    from backend.calculations.potcar_enmax_metadata import (
        generator_selectable_symbols,
        metadata_path,
        validate_metadata,
    )

    path = metadata_path("PBE_64")
    if not path.exists():
        pytest.skip("production POTCAR ENMAX metadata has not been generated from POWER yet")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    assert metadata["synthetic"] is False
    assert validate_metadata(metadata, functional="PBE_64") == []
    # Exactly the datasets Compute's executable generators can select, each one
    # present where atomate2/pymatgen read it at run time, and header values only.
    assert set(metadata["potcars"]) == set(generator_selectable_symbols())
    assert metadata["source"]["library_root"] == "/bmd-db/potcars"
    for symbol, entry in metadata["potcars"].items():
        assert set(entry) == {"TITEL", "ENMAX", "sha256", "library_paths"}, symbol
        assert f"POT_PAW_PBE_64/{symbol}/POTCAR" in entry["library_paths"], symbol
        assert entry["TITEL"].startswith("PAW_PBE ") and symbol in entry["TITEL"].split(), symbol


@pytest.mark.parametrize(
    ("poscar", "symbols"),
    [
        (SI_POSCAR, ["Si"]),
        (AL_POSCAR, ["Al"]),
        (NIO_POSCAR, ["Ni_pv", "O"]),
        (LI2O_POSCAR, ["Li_sv", "O"]),
        (BI2SE3_POSCAR, ["Bi", "Se"]),
        (CUMN_POSCAR, ["Cu_pv", "Mn_pv"]),
    ],
    ids=["Si", "Al", "NiO", "Li2O", "Bi2Se3", "CuMn"],
)
def test_production_metadata_records_the_representative_potcars(monkeypatch, poscar, symbols):
    from backend.calculations import potcar_enmax_metadata

    # The MP24 table's metadata (r2SCAN spec section 13; v2.0.0: atomate2's).
    path = potcar_enmax_metadata.metadata_path("PBE_64", "mp24")
    if not path.exists():
        pytest.skip("production POTCAR ENMAX metadata has not been generated from POWER yet")
    monkeypatch.setattr(gr, "metadata_path", potcar_enmax_metadata.metadata_path)
    # The two-pass relaxation and the static of the Custom PBEsol DOS chain
    # (v2.0.0: PBE; v1.11.0: relaxed_energy; PRs 4-6: electronic_dos).
    plan = _plan(poscar, custom=_base_dos_chain())
    record = _record(plan, 1)
    assert record["metadata"]["synthetic"] is False
    assert record["metadata"]["digest"] == potcar_enmax_metadata.metadata_digest(json.loads(path.read_text()))
    assert [item["symbol"] for item in record["potcars"]] == symbols
    assert _record(plan, 0) == record
    # v1.11.0: relax at the species-dependent cutoff (300-650 eV), the static
    # at max(620, relax + 150); v2.0.0: every stage at the common settings.
    for preview in _previews(plan):
        assert _common(preview["input_set"].incar) == COMMON


# ------------------------------------------------------ two-pass protocol


@pytest.mark.parametrize("desired_output", MANAGED_RELAXING_OUTPUTS)
def test_every_managed_relaxation_is_the_two_pass_protocol(desired_output):
    plan = _plan(desired_output=desired_output)
    stages = plan.workflow_spec.stages
    relaxes = [index for index, stage in enumerate(stages) if stage.stage_type is StageType.RELAX]
    assert relaxes == [0, 1]
    assert [gr.stage_protocol_pass(stages[index]) for index in relaxes] == [1, 2]
    previews = _previews(plan)
    first, final = (previews[index]["input_set"].incar for index in relaxes)
    assert _record(plan, 0) == _record(plan, 1)
    for incar in (first, final):
        assert _common(incar) == COMMON
        for key, value in {"ISMEAR": 0, "SIGMA": 0.2, "IBRION": 2, "ISIF": 3, "PREC": "Accurate",
                           "LREAL": False, "LASPH": True}.items():
            assert incar[key] == value, key
        assert "ADDGRID" not in incar
    assert (first["EDIFF"], first["EDIFFG"]) == (1e-6, -0.01)
    assert (final["EDIFF"], final["EDIFFG"]) == (1e-7, -0.001)


@pytest.mark.parametrize("desired_output", R2SCAN_RELAXING_OUTPUTS)
def test_r2scan_relaxing_outputs_carry_no_two_pass_protocol(desired_output):
    # BMD standard 3 (v1.11.0: these were cases of the test above): the
    # relaxation is the MP24 PBEsol pre-relaxation then the r2SCAN relaxation,
    # with no pass marker and no BMD POTCAR record.
    plan = _plan(desired_output=desired_output)
    stages = plan.workflow_spec.stages
    relaxes = [index for index, stage in enumerate(stages) if stage.stage_type is StageType.RELAX]
    assert relaxes == [0, 1]
    assert [(stages[index].theory, gr.stage_protocol_pass(stages[index])) for index in relaxes] == [
        (Theory.PBESOL, None), (Theory.R2SCAN, None)
    ]
    assert [stages[index].options["r2scan_standard"]["job"] for index in relaxes] == ["pre_relax", "relax"]


def test_second_pass_starts_from_the_first_pass_structure_with_a_new_basis():
    # The two-pass relaxation of the Custom PBEsol DOS chain (v2.0.0: PBE; v1.11.0: relaxed_structure; PRs 4-6: electronic_dos).
    plan = _plan(custom=_base_dos_chain())
    flow = build_atomate2_flow_for_workflow_spec(plan.structure, plan.workflow_spec, resources={"ntasks": 24})
    first, second, _static, _dos = flow.jobs
    reference = second.function_args[0]
    assert reference.uuid == first.uuid and reference.attributes == (("a", "structure"),)
    # No previous directory: no WAVECAR or CHGCAR, so VASP builds a new basis.
    assert "prev_dir" not in second.function_kwargs or second.function_kwargs["prev_dir"] is None
    assert not second.maker.copy_vasp_kwargs


def test_no_large_sigma_handler_in_any_relaxation():
    # The two-pass relaxation of the Custom PBEsol DOS chain (v2.0.0: PBE; v1.11.0:
    # relaxed_energy; PRs 4-6: electronic_dos). The MP24 jobs keep atomate2's
    # own handlers (Custodian policy 2), LargeSigmaHandler included.
    plan = _plan(custom=_base_dos_chain())
    flow = build_atomate2_flow_for_workflow_spec(plan.structure, plan.workflow_spec, resources={"ntasks": 24})
    vasp_jobs = list(flow.jobs)
    names = [[f"{type(h).__module__}.{type(h).__name__}" for h in job.maker.run_vasp_kwargs["handlers"]] for job in vasp_jobs]
    assert LARGE_SIGMA_HANDLER not in names[0] and LARGE_SIGMA_HANDLER not in names[1]
    # The PBEsol static and DOS after it keep LargeSigmaHandler.
    assert LARGE_SIGMA_HANDLER in names[2] and LARGE_SIGMA_HANDLER in names[3]


def test_modifiers_are_carried_by_both_passes():
    # Modifiers of a Custom PBEsol relaxation are set on both passes and kept.
    # (v1.11.0 and PRs 4-6: automatic DFT+U and D3 on Electronic DOS's PBE
    # passes; r2SCAN spec PR 7 moved that relaxation to the r2SCAN standard,
    # which carries neither: test_hse06_relaxes_with_the_r2scan_standard.)
    plan = _plan(NIO_POSCAR, custom=_base_dos_chain(modifiers=["spin_polarized"]))
    first, final, static, dos = (preview["input_set"].incar for preview in _previews(plan))
    for incar in (first, final, static, dos):
        assert incar["ISPIN"] == 2
    assert first["MAGMOM"] == final["MAGMOM"]


def test_hse06_relaxes_with_the_r2scan_standard():
    # r2SCAN spec PR 7 ("HSE06 unchanged, on the r2SCAN geometry"): no PBE
    # stage, so no automatic DFT+U or D3 (method considerations policy 9);
    # v1.11.0 gave NiO U on both PBE passes and Bi2Se3 D3 on both.
    for poscar in (NIO_POSCAR, BI2SE3_POSCAR):
        for output in ("electronic_dos", "electronic_band_structure"):
            plan = _plan(poscar, desired_output=output)
            assert [(stage.stage_type, stage.theory) for stage in plan.workflow_spec.stages][:2] == [
                (StageType.RELAX, Theory.PBESOL), (StageType.RELAX, Theory.R2SCAN)
            ]
            for preview in _previews(plan):
                incar = preview["input_set"].incar
                assert not incar.get("LDAU") and incar.get("IVDW") is None, (output, preview["label"])


def test_the_final_pass_inherits_the_relaxed_magnetic_moments():
    # atomate2 hands the relaxed structure on; its magnetic moments (from the
    # first pass's OUTCAR) are site properties the generator uses for MAGMOM.
    # The two-pass relaxation of the Custom PBEsol DOS chain (v2.0.0: PBE; v1.11.0: relaxed_structure; PRs 4-6: electronic_dos).
    plan = _plan(NIO_POSCAR, custom=_base_dos_chain(modifiers=["spin_polarized"]))
    flow = build_atomate2_flow_for_workflow_spec(plan.structure, plan.workflow_spec, resources={"ntasks": 24})
    generator = flow.jobs[1].maker.input_set_generator
    relaxed = plan.structure.copy()
    moments = [1.7 if site.specie.symbol == "Ni" else 0.1 for site in relaxed]
    relaxed.add_site_property("magmom", moments)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        incar = generator.get_input_set(relaxed, potcar_spec=True).incar
    assert incar["MAGMOM"] == moments
    assert _common(incar) == COMMON


def test_every_stage_writes_site_moments_and_the_common_cutoff():
    # v2.0.0 (Lee Burton, 28 Dec 2026): LORBIT = 11 (output only) with ENCUT
    # 680 eV and ENAUG 1360 eV on every stage, as MP24 writes them. v1.11.0
    # (feb3628) set LORBIT only where its stages asked for it (the adaptive
    # check's spin-polarised pass 2, statics and DOS); the first draft of
    # v2.0.0 kept it on a spin-polarised pass 2 alone.
    for desired_output, poscar in (("electronic_dos", NIO_POSCAR), ("phonons", SI_POSCAR)):
        for preview in _previews(_plan(poscar, desired_output=desired_output)):
            assert _common(preview["input_set"].incar) == COMMON, (desired_output, preview["label"])
    # The relaxation protocol itself owns no cutoff or output tag.
    workflow = WorkflowSpec.from_dict({"stages": [
        _stage("relax", modifiers=["spin_polarized"], options=gr.protocol_option(1)),
        _stage("relax", modifiers=["spin_polarized"], options=gr.protocol_option(2)),
    ]})
    for index in (0, 1):
        assert not set(gr.relaxation_incar_settings(workflow, index)) & set(COMMON)


def test_a_workflow_may_contain_two_bmd_relaxations():
    # v2.0.0 lifts the one-BMD-relaxation-per-workflow limit of v1.11.0
    # (geometry_relaxation_multiple_pairs), which existed only because one
    # adaptive controller owned one directory and one record.
    pair = [_stage("relax", options=gr.protocol_option(1)), _stage("relax", options=gr.protocol_option(2))]
    plan = _plan(custom={"stages": [*pair, *pair, _stage("static"), _stage("dos")]})
    stages = plan.workflow_spec.stages
    assert [gr.stage_protocol_pass(stage) for stage in stages] == [1, 2, 1, 2, None, None]
    incars = [preview["input_set"].incar for preview in _previews(plan)]
    assert [incar["EDIFFG"] for incar in incars[:4]] == [-0.01, -0.001, -0.01, -0.001]
    directories = workflow_stage_directories(plan.workflow_spec)
    assert len(set(directories)) == len(directories) == 6
    flow = build_atomate2_flow_for_workflow_spec(plan.structure, plan.workflow_spec, resources={"ntasks": 24})
    jobs = flow.jobs
    assert [job.name for job in jobs] == list(directories)
    assert jobs[0].function_args == (plan.structure,)
    # Each stage reads the structure of the stage directly before it: pass 2
    # its own pass 1, the second pair the first pair's pass 2, and the static
    # the second pair's pass 2 (the nearest preceding relaxation).
    for index in range(1, 5):
        reference = jobs[index].function_args[0]
        assert reference.uuid == jobs[index - 1].uuid and reference.attributes == (("a", "structure"),)
    assert jobs[4].function_kwargs["prev_dir"].uuid == jobs[3].uuid
    assert jobs[5].function_args[0].uuid == jobs[4].uuid


def test_a_pass_2_must_follow_its_own_pass_1_in_every_pair():
    pair = [_stage("relax", options=gr.protocol_option(1)), _stage("relax", options=gr.protocol_option(2))]
    for stages in (
        [*pair, _stage("relax", options=gr.protocol_option(2)), _stage("dos")],
        [*pair, _stage("relax", options=gr.protocol_option(1)), _stage("dos")],
    ):
        with pytest.raises(CalculationValidationError) as excinfo:
            validate_user_workflow_spec(WorkflowSpec.from_dict({"stages": stages}))
        assert excinfo.value.diagnostic["code"] == "geometry_relaxation_pairing_invalid"


def test_new_calculations_use_protocol_version_2_and_stored_version_1_still_validates():
    assert gr.PROTOCOL_VERSION == 2 and gr.STORED_PROTOCOL_VERSIONS == {1, 2}
    assert gr.protocol_option(1)["geometry_relaxation"]["version"] == 2
    old = {"protocol": gr.PROTOCOL_ID, "version": 1}
    stages = [_stage("relax", options={"geometry_relaxation": {**old, "pass": 1}}),
              _stage("relax", options={"geometry_relaxation": {**old, "pass": 2}}), _stage("static"), _stage("dos")]
    # A stored v1.11.0 workflow (its results are read through this validation).
    validate_workflow_spec(WorkflowSpec.from_dict({"stages": stages}))
    # A client asking for version 1 is told to use version 2.
    with pytest.raises(CalculationValidationError) as excinfo:
        validate_user_workflow_spec(WorkflowSpec.from_dict({"stages": stages}))
    assert excinfo.value.diagnostic["code"] == "geometry_relaxation_version_not_current"


# ------------------------------------------------------------ Custom workflows


def test_custom_relaxations_keep_their_explicit_stages():
    # Decision D1: a Custom PBEsol relaxation must precede a PBEsol analysis, so
    # each relaxation is followed by a PBEsol static and DOS (v2.0.0: PBE;
    # v1.11.0: the relaxations alone).
    analysis = [_stage("static"), _stage("dos")]
    single = _plan(custom={"stages": [_stage("relax"), *analysis]})
    assert len(single.workflow_spec.stages) == 3
    assert gr.stage_protocol_pass(single.workflow_spec.stages[0]) is None
    incar = _previews(single)[0]["input_set"].incar
    assert (incar["EDIFF"], incar["EDIFFG"]) == (1e-6, -0.01)
    assert _common(incar) == COMMON
    # An existing two-relaxation Custom workflow is not reinterpreted.
    double = _plan(custom={"stages": [_stage("relax"), _stage("relax"), *analysis]})
    assert [gr.stage_protocol_pass(stage) for stage in double.workflow_spec.stages] == [None] * 4
    assert [(i["EDIFF"], i["EDIFFG"]) for i in (p["input_set"].incar for p in _previews(double)[:2])] == [
        (1e-6, -0.01),
        (1e-6, -0.01),
    ]


def test_custom_workflows_can_request_the_canonical_relaxation():
    # Decision D1: the PBE relaxation precedes a PBE DOS (v1.11.0: no DOS stage).
    stages = [_stage("relax", options=gr.protocol_option(1)), _stage("relax", options=gr.protocol_option(2)),
              _stage("static"), _stage("dos")]
    plan = _plan(custom={"stages": stages})
    first, final, static, _dos = (p["input_set"].incar for p in _previews(plan))
    assert (first["EDIFFG"], final["EDIFFG"]) == (-0.01, -0.001)
    # The static keeps its own methodology at the common settings (v1.11.0:
    # 700 eV, the highest relaxation cutoff the adaptive controller could
    # accept, 550 + 150 eV).
    assert _common(static) == COMMON
    # The static records its own POTCARs.
    assert [item["symbol"] for item in plan.workflow_spec.stages[2].options["potcar_identity"]["potcars"]] == ["Si"]
    from backend.calculations.registry import calculation_form_options

    recipes = {item["value"]: item for item in calculation_form_options()["recipes"]}
    # Decision A2: the browser's BMD Standard Geometry Relaxation recipe is the
    # r2SCAN standard's pair, PBEsol then r2SCAN (v1.11.0: PBE passes 1 and 2);
    # the PBE protocol option above stays available to the machine API.
    recipe_stages = recipes["geometry_relaxation"]["workflow_spec"]["stages"]
    assert [(stage["theory"], stage["options"]["r2scan_standard"]["job"]) for stage in recipe_stages] == [
        ("pbesol", "pre_relax"),
        ("r2scan", "relax"),
    ]


@pytest.mark.parametrize(
    "stages",
    [
        [_stage("relax", options=gr.protocol_option(1))],
        [_stage("relax", options=gr.protocol_option(2))],
        [_stage("relax", options=gr.protocol_option(1)), _stage("static")],
        [_stage("relax", options=gr.protocol_option(1)), _stage("relax", "pbesol", ["spin_polarized"], gr.protocol_option(2))],
        [_stage("static", options=gr.protocol_option(1))],
        [_stage("relax", options={"geometry_relaxation": {"protocol": gr.PROTOCOL_ID, "version": 3, "pass": 1}})],
    ],
    ids=["pass1_alone", "pass2_alone", "pass1_then_static", "mismatched_modifiers", "static_marked", "unknown_version"],
)
def test_malformed_custom_protocol_requests_are_refused(stages):
    with pytest.raises(CalculationValidationError):
        validate_user_workflow_spec(WorkflowSpec.from_dict({"stages": stages}))


def test_a_client_cannot_supply_a_potcar_record_and_an_echoed_record_is_replaced():
    # The two-pass relaxation, echoed as a Custom workflow that decision D1
    # accepts (PBEsol phonon forces follow it, r2SCAN spec section 13; v2.0.0:
    # PBE; v1.11.0: relaxed_structure).
    plan = _plan(desired_output="phonons")
    echoed = WorkflowSpec.from_dict(plan.submission_spec["flow_spec"]["workflow_spec"])
    stages = [stage.to_dict() for stage in echoed.stages]
    stages[0]["options"]["potcar_identity"]["max_enmax_ev"] = 1.0  # tampered in transit
    with pytest.raises(CalculationValidationError):
        validate_user_workflow_spec(WorkflowSpec.from_dict({"stages": stages}))
    canonical = canonical_custom_workflow_spec(WorkflowSpec.from_dict({"stages": stages}))
    assert all("potcar_identity" not in stage.options for stage in canonical.stages)
    assert [gr.stage_protocol_pass(stage) for stage in canonical.stages] == [1, 2, None]


# ------------------------------------------------------------- phonons


def test_custom_nio_phonons_use_plain_pbesol_forces_at_the_relaxation_settings():
    # D1 regression: the relaxation was plain PBE but pymatgen added U(Ni) to the forces
    # (PBEsol since phonon workflow 4).
    plan = _plan(NIO_POSCAR, custom={"stages": [_stage("relax"), _stage("phonon_forces")]})
    relax, forces = (preview["input_set"].incar for preview in _previews(plan))
    for key in ("LDAU", "LDAUU", "LDAUL", "LDAUJ", "LDAUTYPE", "LMAXMIX"):
        assert key not in relax and key not in forces, key
    assert _common(forces) == _common(relax) == COMMON
    assert _record(plan, 0) == _record(plan, 1)
    assert (relax["ISMEAR"], relax["SIGMA"]) == (forces["ISMEAR"], forces["SIGMA"]) == (0, 0.2)  # D2
    assert "ADDGRID" not in relax and "ADDGRID" not in forces  # D3
    assert (relax["EDIFF"], relax["EDIFFG"]) == (1e-7, -0.001)


def test_phonon_forces_share_the_final_relaxation_settings_and_smearing_policy():
    plan = _plan(desired_output="phonons")
    previews = _previews(plan)
    final, forces = previews[1]["input_set"].incar, previews[2]["input_set"].incar
    # v1.11.0: the forces ran at the adaptive controller's probe cutoff
    # (850 eV here) and the final pass at 550 eV; v2.0.0: both at 680 eV.
    assert _common(forces) == _common(final) == COMMON
    assert (forces["ISMEAR"], forces["SIGMA"]) == (final["ISMEAR"], final["SIGMA"])
    flow = build_atomate2_flow_for_workflow_spec(plan.structure, plan.workflow_spec, resources={"ntasks": 24})
    relax_handlers = [f"{type(h).__module__}.{type(h).__name__}" for h in flow.jobs[1].maker.run_vasp_kwargs["handlers"]]
    phonon_jobs = {job.name: job for job in flow.jobs[2].jobs}
    force_maker = phonon_jobs["run_phonon_displacements"].function_kwargs["phonon_maker"]
    force_handlers = [f"{type(h).__module__}.{type(h).__name__}" for h in force_maker.run_vasp_kwargs["handlers"]]
    assert LARGE_SIGMA_HANDLER not in relax_handlers and LARGE_SIGMA_HANDLER not in force_handlers
    assert _common(force_maker.input_set_generator.user_incar_settings) == COMMON


def test_a_phonon_potcar_record_differing_from_its_relaxation_is_refused():
    plan = _plan(desired_output="phonons")
    stages = [stage.to_dict() for stage in plan.workflow_spec.stages]
    stages[2]["options"]["potcar_identity"]["potcars"][0]["sha256"] = "0" * 64
    with pytest.raises(CalculationValidationError) as excinfo:
        validate_workflow_spec(WorkflowSpec.from_dict({"stages": stages, "recipe": "phonons"}))
    # v1.11.0: phonon_cutoff_mismatch (the records also carried the cutoff).
    assert excinfo.value.diagnostic["code"] == "phonon_potcar_mismatch"


# ------------------------------------------------- downstream stages unchanged


def test_downstream_stage_inputs_do_not_depend_on_the_relaxation_protocol():
    # The same static, DOS and band-structure inputs as a workflow whose
    # relaxation carries no protocol (the historical form).
    for output in ("relaxed_energy", "electronic_dos", "electronic_band_structure"):
        plan = _plan(desired_output=output)
        protocol = _previews(plan)[2:]
        # The same automatic treatments (always-on spin, policy v8) on both sides.
        resolved = plan.workflow_spec.stages
        historical = WorkflowSpec(
            [
                StageSpec(StageType.RELAX, Theory.PBE, resolved[0].modifiers),
                *(
                    StageSpec(base.stage_type, base.theory, treated.modifiers, label=base.label)
                    for base, treated in zip(desired_output_workflow_spec(output).stages[2:], resolved[2:])
                ),
            ],
        )
        from backend.generated_inputs import generated_input_stage_previews

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            legacy = generated_input_stage_previews(plan.structure, historical, resources=plan.execution_resources)[1:]
        for new, old in zip(protocol, legacy):
            new_incar, old_incar = dict(new["input_set"].incar), dict(old["input_set"].incar)
            # v1.11.0: the statics (and PBE stages reading their charge
            # density) also differed in ENCUT, by the adaptive controller's
            # floor; v2.0.0: every stage at the common settings, so nothing differs.
            assert new_incar == old_incar, output
            assert str(new["input_set"].kpoints) == str(old["input_set"].kpoints), output


# --------------------------------------------------- plan identity and parity


def test_plan_digest_follows_the_potcar_record_and_the_protocol(monkeypatch, tmp_path):
    # The two-pass relaxation of the Custom PBEsol DOS chain (v2.0.0: PBE; v1.11.0: relaxed_structure; PRs 4-6: electronic_dos).
    plan = _plan(custom=_base_dos_chain())
    digest = compute_plan_digest(structure=plan.structure, submission_spec=plan.submission_spec, stage_previews=_previews(plan))
    again = _plan(custom=_base_dos_chain())
    assert digest == compute_plan_digest(structure=again.structure, submission_spec=again.submission_spec, stage_previews=_previews(again))
    use_enmax_metadata(monkeypatch, tmp_path / "enmax.json", synthetic_enmax_metadata({"Si": 430.0}))
    other = _plan(custom=_base_dos_chain())
    assert _record(other, 0)["max_enmax_ev"] == 430.0
    assert digest != compute_plan_digest(structure=other.structure, submission_spec=other.submission_spec, stage_previews=_previews(other))
    monkeypatch.undo()
    from compute_api import plan_digest

    material = plan_digest.stage_input_material(_previews(plan))
    assert material[0]["geometry_relaxation"]["protocol"] == {"id": gr.PROTOCOL_ID, "version": gr.PROTOCOL_VERSION}
    assert material[1]["geometry_relaxation"]["pass"] == 2
    assert material[1]["geometry_relaxation"]["custodian_excluded_handlers"] == [LARGE_SIGMA_HANDLER]


def test_browser_and_api_freeze_the_same_potcar_records():
    from starlette.requests import Request

    request = Request({"type": "http", "method": "POST", "path": "/build-workflow", "headers": []})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        response = main.build_workflow(
            request, structure=SI_POSCAR, fmt="poscar", purpose=None, theory=None, modifiers=None,
            cpus=None, memory_gb=None, walltime=None, queue=None, workflow_spec_json=None,
            workflow="phonons", method=None,
        )
    assert response.status_code == 200
    api = _plan(desired_output="phonons")
    assert response.context["submission_spec"]["flow_spec"]["workflow_spec"] == api.submission_spec["flow_spec"]["workflow_spec"]
    assert response.context["generated_inputs"]["incar"] == api.generated_inputs["incar"]


# ------------------------------------------------------ historical records


def test_a_workflow_without_potcar_records_builds_with_the_current_settings():
    # v1.11.0 (feb3628) rebuilt such a workflow (recorded before the protocol)
    # with phonon workflow v1's precursor settings: ENCUT 700, ADDGRID. v2.0.0
    # never rebuilds a stored plan (a stored run keeps the runtime package it
    # shipped with), so those settings were unreachable and are removed: any
    # workflow builds with the current protocol and common settings.
    structure = parse_structure(SI_POSCAR)
    historical = WorkflowSpec([StageSpec(StageType.RELAX, Theory.PBE), StageSpec(StageType.PHONON_FORCES, Theory.PBE)])
    flow = build_atomate2_flow_for_workflow_spec(structure, historical, resources={"ntasks": 24})
    relax = flow.jobs[0].maker.input_set_generator.user_incar_settings
    assert (relax["EDIFF"], relax["EDIFFG"], relax["ADDGRID"]) == (1e-7, -1e-3, None)
    assert _common(relax) == COMMON
    phonon_jobs = {job.name: job for job in flow.jobs[1].jobs}
    force = phonon_jobs["run_phonon_displacements"].function_kwargs["phonon_maker"].input_set_generator
    assert _common(force.user_incar_settings) == COMMON
    assert gr.runtime_potcar_check({"workflow_spec": historical.to_dict()})["status"] == "not_applicable"


def test_the_runtime_check_reads_stored_v111_cutoff_records_too():
    record = _v111_record([245.0], 350)
    record["potcars"][0]["symbol"] = "Si"
    flow_spec = {"workflow_spec": {"stages": [{"stage_type": "relax", "options": {"plane_wave_cutoff": record}}]}}
    assert gr.recorded_potcars(flow_spec) == {"Si": {"functional": "PBE_64", "TITEL": "T", "ENMAX": 245.0, "sha256": "0" * 64}}


# ------------------------------------------------ run-time POTCAR check


def test_runtime_check_compares_the_recorded_enmax_with_the_installed_potcars(tmp_path):
    from backend.runtime_environment import RuntimeParityError, enforce_runtime_environment
    from test_runtime_environment import Settings, lookup, prepared, spec_for, PRODUCTION

    # The two-pass relaxation of the Custom PBEsol DOS chain (v2.0.0: PBE; v1.11.0: relaxed_structure; PRs 4-6: electronic_dos).
    plan = _plan(custom=_base_dos_chain())
    flow_spec = plan.submission_spec["flow_spec"]
    assert gr.runtime_potcar_check(flow_spec, potcar_loader=synthetic_potcar_loader)["status"] == "passed"

    def changed(symbol, functional):
        potcar = synthetic_potcar_loader(symbol, functional)
        potcar.keywords["ENMAX"] = 300.0
        return potcar

    result = gr.runtime_potcar_check(flow_spec, potcar_loader=changed)
    assert result["status"] == "failed" and "ENMAX" in result["problems"][0]

    spec = spec_for(tmp_path, prepared())
    spec["flow_spec"] = flow_spec
    with pytest.raises(RuntimeParityError, match="POTCAR Si differs"):
        enforce_runtime_environment(spec, version_lookup=lookup(PRODUCTION), settings=Settings(), environ={},
                                    potcar_loader=changed)
    record = json.loads((tmp_path / "runtime_environment.json").read_text())
    assert record["plane_wave_cutoff_potcars"]["status"] == "failed"


# --------------------------------------------------------- stress diagnostic


def _relax_vasprun(stress, initial_a=5.40, final_a=5.43, steps=3, converged=True):
    def silicon(a):
        return Structure(Lattice.cubic(a), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])

    return SimpleNamespace(
        ionic_steps=[{"stress": stress}] * steps,
        converged_ionic=converged,
        converged_electronic=True,
        initial_structure=silicon(initial_a),
        final_structure=silicon(final_a),
    )


def test_stress_diagnostic_reports_pressure_largest_component_and_cell_change():
    stress = [[-0.6, 0.1, 0.0], [0.1, -0.9, 0.0], [0.0, 0.0, -1.2]]
    payload = geometry_relaxation_diagnostic(_relax_vasprun(stress), stage_index=2)
    residual = payload["residual_stress"]
    assert residual["stress_tensor_kbar"] == stress
    assert residual["hydrostatic_pressure_kbar"] == pytest.approx(-0.9)
    assert residual["max_abs_component_kbar"] == pytest.approx(1.2)
    assert payload["vasp_reported"]["converged_ionic"] is True
    assert "EDIFFG force criterion" in payload["vasp_reported"]["criterion"]
    assert payload["ionic_steps"] == 3 and payload["stage_index"] == 2
    change = payload["cell_change"]["change_percent"]
    assert change["a"] == pytest.approx(100 * (5.43 - 5.40) / 5.40, abs=1e-4)
    assert change["volume"] == pytest.approx(100 * ((5.43 / 5.40) ** 3 - 1), abs=1e-3)


# v2.0.0 (Lee Burton, 28 Dec 2026: "just take these kbar old criterions out"):
# the 1/2/5 kbar levels and the 0.5 % volume-change review flag are removed;
# the plain values are reported with no BMD threshold or label.
@pytest.mark.parametrize(
    "stress",
    [
        [[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]],
        [[3.0, 0, 0], [0, 3.0, 0], [0, 0, 3.0]],
        [[9.0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ],
)
def test_stress_and_cell_change_are_plain_values_without_a_level(stress):
    payload = geometry_relaxation_diagnostic(_relax_vasprun(stress, converged=True))
    residual = payload["residual_stress"]
    assert payload["status"] == "available"
    assert set(residual) == {"stress_tensor_kbar", "hydrostatic_pressure_kbar", "max_abs_component_kbar", "sign_convention"}
    assert set(payload["cell_change"]) == {"initial", "final", "change_percent", "angle_change_degrees"}


def test_the_results_page_shows_the_plain_stress_and_volume_change():
    from test_geometry_convergence_records import _render_results

    payload = geometry_relaxation_diagnostic(_relax_vasprun([[9.0, 0, 0], [0, 0, 0], [0, 0, 0]]), stage_index=2)
    html = _render_results({"geometry_relaxation": payload})
    assert "P = 3.0 kbar; max |&sigma;| = 9.0 kbar" in html
    assert "Final-Pass Volume Change" in html
    for label in ("within reference", "(review)", "(large)", "Reference:", "diagnostic)"):
        assert label not in html


def test_the_final_relaxation_of_every_plan_gets_the_plain_values(tmp_path):
    # The two-pass relaxation followed by other stages: the Custom PBEsol DOS
    # chain (v2.0.0: PBE; v1.11.0: relaxed_energy; PRs 4-6: electronic_dos).
    plan = _plan(custom=_base_dos_chain())
    spec = json.loads(json.dumps(plan.submission_spec))
    spec["paths"]["run_dir"] = "/bmd-db/guest/flows/run"
    spec["paths"].pop("result_dir", None)
    location = results_location_from_submission_spec(spec)
    directories = workflow_stage_directories(plan.workflow_spec)
    assert location["optional_result_file_paths"][GEOMETRY_RELAXATION_VASPRUN_KEY] == (
        # Pass 2 itself (v1.11.0: the adaptive controller's accepted/ copy).
        f"/bmd-db/guest/flows/run/{directories[1]}/vasprun.xml"
    )
    workflow = spec["flow_spec"]["workflow_spec"]
    vasprun = _relax_vasprun([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
    payload = _geometry_relaxation_payload(
        workflow, vasprun=None, local_paths={GEOMETRY_RELAXATION_VASPRUN_KEY: "x"},
        vasprun_class=lambda *args, **kwargs: vasprun,
    )
    assert payload["status"] == "available" and payload["stage_index"] == 2
    # Every plan's final relaxation, with or without a cutoff record, the
    # r2SCAN standard's included (v1.11.0: only relaxations with a
    # plane_wave_cutoff record).
    historical = {"stages": [{"stage_type": "relax", "options": {}}, {"stage_type": "static", "options": {}}]}
    assert _geometry_relaxation_payload(historical, vasprun=vasprun, local_paths={}, vasprun_class=None)["status"] == "unavailable"
    for output in ("relaxed_structure", "relaxed_energy"):
        r2scan = _plan(desired_output=output)
        spec = json.loads(json.dumps(r2scan.submission_spec))
        spec["paths"]["run_dir"] = "/bmd-db/guest/flows/run"
        spec["paths"].pop("result_dir", None)
        location = results_location_from_submission_spec(spec)
        paths = location["optional_result_file_paths"]
        payload = _geometry_relaxation_payload(
            spec["flow_spec"]["workflow_spec"], vasprun=vasprun,
            local_paths={GEOMETRY_RELAXATION_VASPRUN_KEY: "x"} if GEOMETRY_RELAXATION_VASPRUN_KEY in paths else {},
            vasprun_class=lambda *args, **kwargs: vasprun,
        )
        assert payload["status"] == "available"
        # Relaxed Energy reads its relaxation's own vasprun.xml; Relaxed
        # Structure reports the relaxation itself.
        assert (GEOMETRY_RELAXATION_VASPRUN_KEY in paths) == (output == "relaxed_energy")


# ----------------------------------------------- one cutoff on every stage


def _encuts(plan):
    return [(p["stage_spec"].stage_type.value, p["input_set"].incar.get("ENCUT"), p["input_set"].incar.get("ENAUG"))
            for p in _previews(plan)]


@pytest.mark.parametrize("enmax", [{"Li_sv": 499.0, "O": 400.0}, {"Si": 245.0}], ids=["Li2O_650", "Si_350"])
def test_every_stage_runs_at_680_ev_whatever_its_potcars(monkeypatch, tmp_path, enmax):
    # v2.0.0 (Lee Burton, 28 Dec 2026: "i want the vasp settings to be
    # consistent across all bmd functions"): ENCUT 680 eV, ENAUG 1360 eV on
    # every stage. v1.11.0 (feb3628) ran, for Li2O (650 eV rule): Electronic
    # DOS relax 650, 650, static 800, DOS 620; Custom relax/static/DOS 650; a
    # Custom static then DOS 650; and for Si (350 eV rule): relax 350, static
    # 620, DOS 620 (static_energy_cutoff/1, max(620, rule, relaxation cutoff
    # + 150)). These tests replace test_static_never_uses_a_lower_cutoff_than_its_relaxation,
    # test_static_keeps_its_own_cutoff_when_it_is_higher and
    # test_static_cutoff_rule_does_not_touch_historical_workflows.
    use_enmax_metadata(monkeypatch, tmp_path / "enmax.json", synthetic_enmax_metadata(enmax))
    poscar = LI2O_POSCAR if "Li_sv" in enmax else SI_POSCAR
    plans = [_plan(poscar, desired_output=output) for output in
             ("relaxed_energy", "relaxed_structure", "electronic_dos", "electronic_band_structure",
              "energy_only", "phase_diagram_static")]
    for terminal in ("dos", "band_structure"):
        plans.append(_plan(poscar, custom={"stages": [_stage("relax"), _stage("static"), _stage(terminal)]}))
    plans.append(_plan(poscar, custom={"stages": [_stage("static"), _stage("dos")]}))
    if poscar == SI_POSCAR:
        plans.append(_plan(poscar, desired_output="phonons"))
    for plan in plans:
        assert {(encut, enaug) for _type, encut, enaug in _encuts(plan)} == {(680, 1360)}, _encuts(plan)


def test_a_workflow_recorded_without_records_previews_at_the_common_settings():
    # v1.11.0: [580, 620] (the stage-definition defaults).
    structure = parse_structure(SI_POSCAR)
    historical = WorkflowSpec([StageSpec(StageType.RELAX, Theory.PBE), StageSpec(StageType.STATIC, Theory.PBE)])
    from backend.generated_inputs import generated_input_stage_previews

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        previews = generated_input_stage_previews(structure, historical, resources={"ntasks": 24})
    assert [_common(p["input_set"].incar) for p in previews] == [COMMON, COMMON]


# ---------------------------------------------- browser Custom workflow builder


def _jsdom_available() -> bool:
    import shutil
    import subprocess

    if shutil.which("node") is None:
        return False
    return subprocess.run(["node", "-e", "require('jsdom')"], capture_output=True).returncode == 0


_BUILDER_HARNESS = r"""
const fs = require("fs");
const { JSDOM, VirtualConsole } = require("jsdom");
const dom = new JSDOM(fs.readFileSync(process.argv[2], "utf8"), { runScripts: "dangerously", virtualConsole: new VirtualConsole() });
const w = dom.window, d = w.document;
d.dispatchEvent(new w.Event("DOMContentLoaded"));
const fire = (el, type) => el.dispatchEvent(new w.Event(type, { bubbles: true }));
const cards = () => Array.from(d.querySelectorAll("#workflow-stage-list [data-workflow-stage]"));
const snapshot = (label) => ({
  label,
  workflow: JSON.parse(d.getElementById("workflow-spec-json").value),
  passes: cards().map((c) => c.getAttribute("data-protocol-pass")),
  typeDisabled: cards().map((c) => c.querySelector("[data-stage-type]").disabled),
  addRelaxationHidden: d.getElementById("add-geometry-relaxation").hidden,
});
const out = [snapshot("initial")];
for (const step of JSON.parse(fs.readFileSync(process.argv[3], "utf8"))) {
  if (step.op === "desired") { const s = d.getElementById("desired-output-select"); s.value = step.value; fire(s, "change"); }
  if (step.op === "addRelaxation") { d.getElementById("add-geometry-relaxation").click(); }
  if (step.op === "add") { d.getElementById("add-workflow-stage").click(); }
  if (step.op === "modifier") { const s = cards()[step.stage].querySelector(`[data-stage-modifier][value="${step.value}"]`); s.checked = step.checked; fire(s, "change"); }
  if (step.op === "remove") { cards()[step.stage].querySelector("[data-remove-stage]").click(); }
  out.push(snapshot(step.op));
}
process.stdout.write(JSON.stringify(out));
"""


def _run_builder(html, steps, tmp_path):
    import re
    import subprocess

    page = tmp_path / "page.html"
    page.write_text(re.sub(r'<script src="[^"]*"></script>', "", html), encoding="utf-8")
    (tmp_path / "steps.json").write_text(json.dumps(steps), encoding="utf-8")
    (tmp_path / "harness.js").write_text(_BUILDER_HARNESS, encoding="utf-8")
    result = subprocess.run(
        ["node", str(tmp_path / "harness.js"), str(page), str(tmp_path / "steps.json")],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _custom_page(stages):
    response = soc_cases.build_route(
        SI_POSCAR, workflow="custom", workflow_spec=WorkflowSpec.from_dict({"stages": stages})
    )
    assert response.status_code == 200, response.context.get("calculation_error")
    return response


def _stage_signature(workflow):
    return [
        (stage["stage_type"], stage["theory"], tuple(stage["modifiers"]),
         (stage["options"].get("geometry_relaxation") or {}).get("pass"))
        for stage in workflow["stages"]
    ]


@pytest.mark.skipif(not _jsdom_available(), reason="Node.js with jsdom is not available")
def test_browser_custom_builder_adds_the_bmd_standard_relaxation(tmp_path):
    # BMD standard 3: the button adds the recipe's two stages, a PBEsol
    # pre-relaxation then an r2SCAN relaxation, unmarked (v1.11.0: PBE passes
    # 1 and 2 after a PBE static; that static alone is now refused by decision
    # D1, so the page starts from an r2SCAN static).
    from backend.calculations import r2scan_standard
    from backend.calculations.registry import calculation_form_options

    response = _custom_page([_stage("static", theory="r2scan")])
    states = _run_builder(
        response.template.render(response.context),
        [{"op": "addRelaxation"}, {"op": "add"}],
        tmp_path,
    )
    initial, added, single = states
    assert initial["addRelaxationHidden"] is False
    assert _stage_signature(added["workflow"]) == [
        ("static", "r2scan", (), None), ("relax", "pbesol", (), None), ("relax", "r2scan", (), None)
    ]
    (recipe,) = [
        recipe for recipe in calculation_form_options()["recipes"] if recipe["value"] == "geometry_relaxation"
    ]
    # The browser posts only pass markers as stage options, so the pair is
    # posted unmarked; each stage still builds the recipe's job, the PBEsol
    # relaxation through the server's pre-relax marking by position (r2SCAN
    # spec section 13.5; v2.0.0: implicitly, as the only PBEsol relaxation).
    assert [stage["options"] for stage in added["workflow"]["stages"][1:]] == [{}, {}]
    posted = r2scan_standard.mark_custom_pre_relaxations(WorkflowSpec.from_dict(added["workflow"]).stages)[1:]
    assert [r2scan_standard.implicit_job(stage) for stage in posted] == [
        stage["options"]["r2scan_standard"]["job"] for stage in recipe["workflow_spec"]["stages"]
    ] == ["pre_relax", "relax"]
    assert added["passes"] == [None, None, None]
    # What the browser posts is a valid Custom workflow.
    validate_user_workflow_spec(WorkflowSpec.from_dict(added["workflow"]))
    # Add Stage still adds a single, unmarked stage.
    assert single["passes"] == [None, None, None, None]


@pytest.mark.skipif(not _jsdom_available(), reason="Node.js with jsdom is not available")
def test_browser_custom_builder_mirrors_and_removes_the_pbesol_passes(tmp_path):
    # The PBEsol two-pass relaxation of the declared exceptions (r2SCAN spec
    # section 13; v2.0.0: PBE), rendered by the server before a PBEsol static
    # and DOS (decision D1), keeps its pair behaviour (v1.11.0: added by the
    # button after a PBE static).
    response = _custom_page(
        [_stage("relax", options=gr.protocol_option(1)), _stage("relax", options=gr.protocol_option(2)),
         _stage("static"), _stage("dos")]
    )
    states = _run_builder(
        response.template.render(response.context),
        [
            {"op": "modifier", "stage": 0, "value": "spin_polarized", "checked": True},
            {"op": "remove", "stage": 1},
        ],
        tmp_path,
    )
    initial, mirrored, removed = states
    assert initial["passes"] == ["1", "2", None, None]
    assert initial["workflow"]["stages"][0]["options"] == gr.protocol_option(1)
    assert initial["typeDisabled"] == [True, True, False, False]
    # An Advanced Option on one pass is applied to both.
    assert [stage[2] for stage in _stage_signature(mirrored["workflow"])][:2] == [("spin_polarized",), ("spin_polarized",)]
    # Removing either pass removes the whole relaxation.
    assert removed["passes"] == [None, None]


@pytest.mark.skipif(not _jsdom_available(), reason="Node.js with jsdom is not available")
def test_browser_custom_builder_preserves_passes_after_build_and_single_relaxations(tmp_path):
    # Decision D1: the PBEsol relaxations precede a PBEsol static and DOS
    # (v2.0.0: PBE; v1.11.0: the three relaxations alone).
    stages = [_stage("relax", options=gr.protocol_option(1)), _stage("relax", options=gr.protocol_option(2)), _stage("relax"),
              _stage("static"), _stage("dos")]
    response = _custom_page(stages)
    (initial,) = _run_builder(response.template.render(response.context), [], tmp_path)
    # Server-rendered cards keep the passes; the frozen cutoff is never posted back.
    assert initial["passes"] == ["1", "2", None, None, None]
    assert _stage_signature(initial["workflow"]) == [
        ("relax", "pbesol", (), 1), ("relax", "pbesol", (), 2), ("relax", "pbesol", (), None),
        ("static", "pbesol", (), None), ("dos", "pbesol", (), None),
    ]
    assert all(set(stage["options"]) <= {"geometry_relaxation"} for stage in initial["workflow"]["stages"])
    # Planned exactly as the machine API plans the same Custom workflow.
    api = _plan(custom={"stages": stages})
    assert response.context["submission_spec"]["flow_spec"]["workflow_spec"] == api.submission_spec["flow_spec"]["workflow_spec"]


@pytest.mark.skipif(not _jsdom_available(), reason="Node.js with jsdom is not available")
def test_switching_a_managed_output_to_custom_keeps_the_canonical_relaxation(tmp_path):
    response = soc_cases.build_route(SI_POSCAR, workflow="relaxed_energy")
    states = _run_builder(response.template.render(response.context), [{"op": "desired", "value": "custom"}], tmp_path)
    assert states[0]["addRelaxationHidden"] is True
    # BMD standard 3: Relaxed Energy's stages are the MP24 jobs, which a Custom
    # workflow takes unmarked (v1.11.0: PBE passes 1 and 2, then a PBE static).
    assert _stage_signature(states[1]["workflow"]) == [
        ("relax", "pbesol", (), None), ("relax", "r2scan", (), None), ("static", "r2scan", (), None)
    ]
    assert states[1]["addRelaxationHidden"] is False
