"""Structure searches of compositions in BMD's SOC screen (Au and others).

BMD applies SOC to every PBE stage except Geometry Optimisation
(docs/methodology.md section 2; default_treatments._apply_soc). A search
follows the same rule: relaxation steps 1-4 stay without SOC, and the ranking
single point (step 5, from BMD's Static Energy) carries BMD's SOC treatment,
run with vasp_ncl and BMD's zero start moments per candidate. Compositions
outside the screen keep exactly their previous inputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from conftest import synthetic_enmax_metadata, use_enmax_metadata

from backend.structure_search import incar_policy
from backend.structure_search.bridge.launcher import (
    NONCOLLINEAR_EXECUTABLE,
    LauncherSettings,
    NoncollinearIncarError,
    complete_noncollinear_incar,
    poscar_atom_count,
    run_search,
)
from backend.structure_search.search_plan import (
    build_search_plan_from_formula,
    prepare_search_directory,
    render_prepared_files,
    verify_prepared_directory,
)

FIXTURES = Path(__file__).parent / "fixtures" / "structure_search"
BRIDGE_FIXTURES = Path(__file__).parent / "fixtures" / "structure_search_bridge"
# SYNTHETIC ENMAX values (PBE_64 published values for Si, Au, Al).
SEARCH_ENMAX = {"Si": 245.345, "Au": 229.943, "Al": 240.3, "Li_sv": 499.034, "O": 400.0}
GENERATOR = {"commit": "test", "dirty": False}
SOC_TAGS = {"LSORBIT": True, "LNONCOLLINEAR": True, "ISYM": 0, "SAXIS": [0, 0, 1], "GGA_COMPAT": False}


@pytest.fixture(autouse=True)
def search_enmax_metadata(monkeypatch, tmp_path):
    use_enmax_metadata(monkeypatch, tmp_path / "enmax.json", synthetic_enmax_metadata(SEARCH_ENMAX))


def _ladder(*elements):
    return incar_policy.incar_ladder(incar_policy.search_cutoff_record(elements))


# -- INCAR ladder --------------------------------------------------------------------


@pytest.mark.parametrize("elements", [("Au",), ("Au", "Al"), ("Au", "Si")])
def test_only_the_ranking_step_carries_soc_as_in_bmd(elements):
    ladder = _ladder(*elements)
    assert [step.spin_orbit for step in ladder] == [False, False, False, False, True]
    for step in ladder[:4]:
        assert not set(SOC_TAGS) & set(step.settings) and step.settings["ISPIN"] == 1
    ranking = ladder[4].settings
    assert {key: ranking[key] for key in SOC_TAGS} == SOC_TAGS
    assert "ISPIN" not in ranking and "MAGMOM" not in ranking
    # The rest of the ranking step is unchanged: same smearing, ionic settings and cutoff rule.
    assert (ranking["ISMEAR"], ranking["SIGMA"], ranking["IBRION"], ranking["NSW"], ranking["ISIF"]) == (0, 0.05, -1, 0, 2)
    assert ranking["ENCUT"] == incar_policy.ladder_cutoffs(incar_policy.search_cutoff_record(elements))["ranking"]


def test_au_relaxation_steps_are_the_non_soc_ladder():
    # Steps 1-4 of Au differ from Si's only in their composition-level cutoffs.
    au, si = _ladder("Au"), _ladder("Si")
    for a, s in zip(au[:4], si[:4]):
        assert {k: v for k, v in a.settings.items() if k != "ENCUT"} == {k: v for k, v in s.settings.items() if k != "ENCUT"}


def test_au_ranking_step_is_bmds_own_soc_static_for_an_ordinary_au_calculation():
    """Step 5 equals what BMD writes for an ordinary Au Static Energy after a relaxation."""

    from pymatgen.core import Lattice, Structure

    from backend.calculations.default_treatments import resolve_default_treatments
    from backend.calculations.geometry_relaxation import freeze_plane_wave_cutoffs, protocol_relaxation_stages
    from backend.calculations.models import StageSpec, StageType, Theory, WorkflowSpec
    from backend.generated_inputs import generated_input_stage_previews

    gold = Structure(Lattice.cubic(4.08), ["Au"] * 4, [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    base = WorkflowSpec(stages=(*protocol_relaxation_stages(), StageSpec(stage_type=StageType.STATIC, theory=Theory.PBE)))
    resolved = resolve_default_treatments(gold, base)
    assert [t.consideration_id for t in resolved.applied_treatments] == ["soc.heavy_elements"]
    workflow = freeze_plane_wave_cutoffs(gold, resolved.resolved_workflow, potcar_functional="PBE_64")
    static = dict(generated_input_stage_previews(gold, workflow, potcar_functional="PBE_64")[2]["input_set"].incar)
    # BMD's ordinary static: zero start moments, three per atom, which the bridge supplies per candidate.
    assert [float(x) for site in static.pop("MAGMOM") for x in site] == [0.0] * 12
    expected = {k: incar_policy._plain(v) for k, v in static.items() if k not in incar_policy.OUTPUT_ONLY_STATIC_KEYS}
    expected.update(incar_policy.RANKING_IONIC)
    expected.update(incar_policy.RANKING_SMEARING)
    expected["ENCUT"] = incar_policy.ladder_cutoffs(incar_policy.search_cutoff_record(["Au"]))["ranking"]
    wide = incar_policy.search_wide_settings(5)
    wide.pop("ISPIN")
    expected.update(wide)
    assert "ISPIN" not in static
    assert dict(_ladder("Au")[4].settings) == expected


def test_non_soc_compositions_have_no_soc_record_and_no_soc_step():
    for elements in (("Si",), ("Li", "O")):
        record = incar_policy.search_cutoff_record(elements)
        assert incar_policy.soc_record(record) is None
        assert "spin_orbit_coupling" not in incar_policy.incar_policy_record(record)
        assert not any(step.spin_orbit for step in incar_policy.incar_ladder(record))


def test_soc_record_names_bmds_screen_steps_and_per_candidate_inputs():
    soc = incar_policy.soc_record(incar_policy.search_cutoff_record(["Au", "Al"]))
    assert soc["trigger_elements"] == ["Au"]
    assert soc["noncollinear_steps"] == [5] and soc["steps_without_soc"] == [1, 2, 3, 4]
    assert soc["executable"] == "vasp_ncl" == NONCOLLINEAR_EXECUTABLE
    assert soc["verified_on_power"] is False


def test_soc_screen_is_bmds_own_list():
    from backend.calculations.method_considerations import SOC_TRIGGER_ELEMENT_CLASSES

    assert incar_policy.soc_screen_elements(["Au", "Al", "Si", "Pb"]) == ["Au", "Pb"]
    assert set(incar_policy.soc_screen_elements(SOC_TRIGGER_ELEMENT_CLASSES)) == set(SOC_TRIGGER_ELEMENT_CLASSES)


def test_executables_are_bmds():
    from backend.workflows import VASP_NCL_EXECUTABLE, VASP_STANDARD_EXECUTABLE

    from backend.structure_search.bridge import launcher

    assert (launcher.STD_EXECUTABLE, launcher.NONCOLLINEAR_EXECUTABLE) == (VASP_STANDARD_EXECUTABLE, VASP_NCL_EXECUTABLE)
    assert incar_policy.NONCOLLINEAR_EXECUTABLE == VASP_NCL_EXECUTABLE


def test_lsorbit_is_written_only_on_a_soc_step_and_vectors_as_vasp_reads_them():
    with pytest.raises(ValueError, match="LSORBIT"):
        incar_policy.render_incar({"LSORBIT": True})
    assert incar_policy.render_incar({"LSORBIT": True, "SAXIS": [0, 0, 1]}, spin_orbit=True) == (
        "LSORBIT = .TRUE.\nSAXIS = 0 0 1\n"
    )
    with pytest.raises(ValueError, match="MAGMOM"):
        incar_policy.render_incar({"MAGMOM": "3*0"}, spin_orbit=True)


# -- plans -------------------------------------------------------------------------


@pytest.mark.parametrize("formula", ["Au", "AuAl2"])
def test_soc_formula_plans_prepare_and_verify(tmp_path, formula):
    plan = build_search_plan_from_formula(formula, generator=GENERATOR)
    record = plan.record
    assert record["admission"]["decision"] == "admitted"
    soc = record["screening_and_ranking"]["spin_orbit_coupling"]
    assert soc["noncollinear_steps"] == [5]
    assert "spin-orbit" in record["search"]["theory"]
    assert "needs_lab_decision" in record["refinement"]
    texts = {name: entry["text"] for name, entry in record["incar_files"].items()}
    assert all("LSORBIT" not in texts[f"INCAR_{n}"] for n in range(1, 5))
    assert "LSORBIT = .TRUE.\n" in texts["INCAR_5"] and "SAXIS = 0 0 1\n" in texts["INCAR_5"]
    assert "MAGMOM" not in texts["INCAR_5"] and "ISPIN" not in texts["INCAR_5"]
    destination = tmp_path / "search"
    prepare_search_directory(plan, destination, bridge_path="/bmd/placeholder/bmd_bridge.sh", generator=GENERATOR)
    verify_prepared_directory(destination)


def test_si_plans_keep_their_inputs_byte_for_byte():
    """The Si2/Si8 searches: INPUT.txt, POTCAR.spec and INCARs are the input-writer golden files."""

    plan = build_search_plan_from_formula("Si", generator=GENERATOR)
    assert "spin_orbit_coupling" not in plan.record["screening_and_ranking"]
    assert plan.record["search"]["theory"] == "plain PBE, non-magnetic"
    assert plan.record["refinement"]["method"] == "BMD adaptive geometry relaxation, then a plain-PBE static energy"
    files = render_prepared_files(plan, bridge_path="/bmd/placeholder/bmd_bridge.sh", generator=GENERATOR)
    for n in range(1, 6):
        golden = (FIXTURES / "incar_Si" / f"INCAR_{n}").read_bytes()
        assert files[f"Specific/INCAR_{n}"] == golden


# -- launch bridge -------------------------------------------------------------------


def _settings(tmp_path, **overrides):
    values = dict(spool_dir=tmp_path / "spool", search_dir=tmp_path, max_parallel=2, ranks=48,
                  mem="200G", environment={})
    values.update(overrides)
    return LauncherSettings(**values)


def test_noncollinear_steps_run_vasp_ncl_and_others_vasp_std(tmp_path):
    settings = _settings(tmp_path, noncollinear_steps={5})
    assert settings.argv_for_step(4)[-1] == "vasp_std"
    assert settings.argv_for_step(5) == ["srun", "--exact", "--mpi=pmi2", "-n", "48", "--mem=200G", "vasp_ncl"]
    pinned = _settings(tmp_path, launch_mode="mpirun_pinned", noncollinear_steps={5})
    assert pinned.argv_for_step(5) == ["mpirun", "-n", "48", "vasp_ncl"]
    # Without SOC nothing changes.
    assert _settings(tmp_path).argv_for_step(5)[-1] == "vasp_std"


def test_noncollinear_steps_need_a_vasp_std_argument_to_replace(tmp_path):
    with pytest.raises(ValueError, match="vasp_std"):
        _settings(tmp_path, noncollinear_steps={5}, command_template="srun -n {ranks} --mem={mem} my_vasp")
    with pytest.raises(ValueError, match="step numbers"):
        _settings(tmp_path, noncollinear_steps={0})


POSCAR_AU4 = "Au4\n1.0\n4.08 0 0\n0 4.08 0\n0 0 4.08\nAu\n4\nDirect\n0 0 0\n.5 .5 0\n.5 0 .5\n0 .5 .5\n"


def test_poscar_atom_count():
    assert poscar_atom_count(POSCAR_AU4) == 4
    assert poscar_atom_count("x\n1.0\n3 0 0\n0 3 0\n0 0 3\nAu Al\n2 4\nDirect\n") == 6
    assert poscar_atom_count("x\n1.0\n3 0 0\n0 3 0\n0 0 3\n2 4\nDirect\n") == 6  # VASP 4
    with pytest.raises(NoncollinearIncarError):
        poscar_atom_count("x\n1.0\n3 0 0\n")


def test_zero_start_moments_are_appended_per_candidate(tmp_path):
    (tmp_path / "POSCAR").write_text(POSCAR_AU4)
    (tmp_path / "INCAR").write_text("LSORBIT = .TRUE.\nLNONCOLLINEAR = .TRUE.\nKPAR = 4\n")
    assert complete_noncollinear_incar(tmp_path) == "MAGMOM = 12*0"
    assert (tmp_path / "INCAR").read_text().endswith("KPAR = 4\nMAGMOM = 12*0\n")


@pytest.mark.parametrize(("incar", "message"), [
    ("ISPIN = 1\n", "does not set LSORBIT"),
    ("LSORBIT = .TRUE.\nLNONCOLLINEAR = .TRUE.\nMAGMOM = 12*1\n", "already sets MAGMOM"),
])
def test_a_noncollinear_incar_that_cannot_be_completed_is_refused(tmp_path, incar, message):
    (tmp_path / "POSCAR").write_text(POSCAR_AU4)
    (tmp_path / "INCAR").write_text(incar)
    with pytest.raises(NoncollinearIncarError, match=message):
        complete_noncollinear_incar(tmp_path)
    assert (tmp_path / "INCAR").read_text() == incar


def _rig(tmp_path):
    from test_structure_search_bridge_end_to_end_fake import Rig

    return Rig(tmp_path)


def _fake_au_search(rig, specific: Path, **settings) -> dict:
    from test_structure_search_bridge_end_to_end_fake import BRIDGE

    status = run_search(
        [sys.executable, str(BRIDGE_FIXTURES / "fake_uspex.py"), "--search-dir", str(rig.search),
         "--bridge", BRIDGE, "--structures", "2", "--steps", "5", "--parallel", "2", "--specific", str(specific)],
        rig.bridge_environment(), rig.search, rig.settings(max_parallel=2, **settings),
        master_log=rig.root / "master.log",
    )
    assert status == 0, (rig.root / "master.log").read_text()
    return json.loads((rig.search / "fake_uspex_results.json").read_text())


def test_fake_au_search_runs_step_5_non_collinear_with_zero_moments(tmp_path):
    """Generation, the five steps, validity and ranking energies through the real bridge, with fake VASP."""

    plan = build_search_plan_from_formula("Au", generator=GENERATOR)
    specific = tmp_path / "Specific"
    specific.mkdir()
    for name, entry in plan.record["incar_files"].items():
        (specific / name).write_text(entry["text"])
    rig = _rig(tmp_path / "rig")
    soc = plan.record["screening_and_ranking"]["spin_orbit_coupling"]
    results = _fake_au_search(rig, specific, noncollinear_steps=frozenset(soc["noncollinear_steps"]))
    for name, result in results.items():
        assert result["exit_codes"] == [0] * 5 and len(result["energies"]) == 5
        launches = [json.loads(line) for line in (rig.search / name / "bmd_launch.jsonl").read_text().splitlines()]
        assert [record["argv"][-1] for record in launches] == ["vasp_std"] * 4 + ["vasp_ncl"]
        assert [record.get("incar_appended") for record in launches] == [None] * 4 + ["MAGMOM = 3*0"]
    runs = {(Path(r["cwd"]).name, r["key"].split(":")[1]): r for r in rig.srun_records()}
    for (name, step), run in runs.items():
        if step == "5":
            assert run["argv"][-1] == "vasp_ncl"
            assert "LSORBIT = .TRUE." in run["incar"] and run["incar"].endswith("MAGMOM = 3*0\n")
        else:
            assert run["argv"][-1] == "vasp_std"
            assert "LSORBIT" not in run["incar"] and "MAGMOM" not in run["incar"]


def test_fake_si_search_is_unchanged_by_the_soc_support(tmp_path):
    plan = build_search_plan_from_formula("Si", generator=GENERATOR)
    specific = tmp_path / "Specific"
    specific.mkdir()
    for name, entry in plan.record["incar_files"].items():
        (specific / name).write_text(entry["text"])
    rig = _rig(tmp_path / "rig")
    results = _fake_au_search(rig, specific)
    assert all(result["exit_codes"] == [0] * 5 for result in results.values())
    assert {run["argv"][-1] for run in rig.srun_records()} == {"vasp_std"}
    assert not any("MAGMOM" in run["incar"] for run in rig.srun_records())


def test_a_soc_step_whose_incar_cannot_be_completed_fails_the_candidate_without_starting_vasp(tmp_path):
    specific = tmp_path / "Specific"
    specific.mkdir()
    (specific / "INCAR_2").write_text("LSORBIT = .TRUE.\nLNONCOLLINEAR = .TRUE.\nMAGMOM = 3*1\n")
    rig = _rig(tmp_path / "rig")
    from test_structure_search_bridge_end_to_end_fake import BRIDGE

    status = run_search(
        [sys.executable, str(BRIDGE_FIXTURES / "fake_uspex.py"), "--search-dir", str(rig.search),
         "--bridge", BRIDGE, "--structures", "1", "--steps", "2", "--parallel", "1", "--specific", str(specific)],
        rig.bridge_environment(), rig.search, rig.settings(max_parallel=1, noncollinear_steps=frozenset({2})),
        master_log=rig.root / "master.log",
    )
    assert status == 0
    results = json.loads((rig.search / "fake_uspex_results.json").read_text())
    assert results["CalcFold1"]["exit_codes"] == [0, 126]
    assert len(rig.srun_records()) == 1  # step 2 never started VASP
    assert "already sets MAGMOM" in [d for d in rig.done_files() if d["status"] == "126"][0]["reason"]
