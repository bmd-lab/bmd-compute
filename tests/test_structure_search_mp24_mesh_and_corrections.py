"""INCAR policy 6: each candidate's MP24 mesh and Custodian's corrections in the launch bridge.

Steps 3-5 of the ladder are MP24's jobs. Their KSPACING is written per
candidate: 0.22 for step 3 (no previous gap), and for steps 4 and 5 the value
the next job's own MP24 input set computes from the previous step's band gap
(``bridge/kspacing_check``). After each run of steps 3-5 the launcher calls
Custodian's own ``tet``/``dentet`` and ``KspacingMetalHandler`` corrections
(``bridge/custodian_check``) and reruns the step until no handler fires, as
Custodian does, within Custodian's maximum number of corrections.

The parts that run the launch bridge with fake VASP need ``sh`` (Linux), as
every test of ``test_structure_search_bridge_end_to_end_fake.py`` does.
"""

from __future__ import annotations

import json
import sys
import tarfile
import warnings
from pathlib import Path

import pytest

from backend.structure_search import incar_policy
from backend.structure_search.bridge import custodian_check, kspacing_check
from backend.structure_search.bridge.launcher import (
    CANDIDATE_INCAR_REFUSED,
    CORRECTIONS_ARCHIVE_DIR,
    CORRECTIONS_RECORD_FILE,
    KPOINTS_SET_ASIDE,
    CandidateIncarError,
    LauncherSettings,
    _correction_rule,
    _kspacing_rule,
    complete_candidate_kspacing,
    next_step_kspacing_record,
    per_candidate_launch_settings,
    run_search,
)
from backend.structure_search.bridge.protocol import EXIT_CORRECTIONS_FAILED
from backend.structure_search.search_plan import build_search_plan_from_formula

BRIDGE_FIXTURES = Path(__file__).parent / "fixtures" / "structure_search_bridge"
sys.path.insert(0, str(BRIDGE_FIXTURES))
from fake_vasp_outputs import write_outputs  # noqa: E402

GENERATOR = {"name": "bmd-compute", "version": "test", "git_commit": "0" * 40}
SI_POSCAR = "Si\n1.0\n0 2.7 2.7\n2.7 0 2.7\n2.7 2.7 0\nSi\n2\ndirect\n0 0 0\n0.25 0.25 0.25\n"
TET = "Tetrahedron method fails (number of k-points < 4)"
STATIC_INCAR = "ISMEAR = -5\nSIGMA = 0.05\nNSW = 0\nKSPACING = {kspacing}\n"


@pytest.fixture(scope="module")
def plan():
    return build_search_plan_from_formula("Si", generator=GENERATOR)


def _finished_run(folder: Path, *, gap: float | None, kspacing: float = 0.44, step: int = 5,
                  messages: tuple[str, ...] = ()) -> Path:
    """A CalcFold after a fake VASP run of ``step``; returns its output log."""

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "POSCAR").write_text(SI_POSCAR)
    if not (folder / "INCAR").exists():
        (folder / "INCAR").write_text(STATIC_INCAR.format(kspacing=kspacing))
    write_outputs(folder, step, -10.0, gap=gap, kspacing=kspacing)
    log = folder.parent / f"{folder.name}.log"
    log.write_text("".join(f"{line}\n" for line in (" running on 4 total cores", *messages)))
    return log


def _incar(folder: Path) -> dict:
    from pymatgen.io.vasp import Incar

    return dict(Incar.from_file(folder / "INCAR"))


# -- the plan's rules -------------------------------------------------------------------


def test_the_plan_states_the_per_candidate_rules_and_the_launcher_accepts_them(plan, tmp_path):
    rules = plan.record["screening_and_ranking"]["per_candidate"]
    assert rules["kspacing"]["steps"] == {
        "3": {"source": "first job, no previous gap", "value": 0.22},
        "4": {"source": "previous step's band gap", "from_step": 3, "rule": rules["kspacing"]["steps"]["4"]["rule"]},
        "5": {"source": "previous step's band gap", "from_step": 4, "rule": rules["kspacing"]["steps"]["5"]["rule"]},
    }
    assert rules["corrections"]["steps"] == [3, 4, 5]
    assert rules["corrections"]["max_corrections"] == 5
    assert rules["corrections"]["vasp_errors"] == ["tet", "dentet"]
    for name, entry in plan.record["incar_files"].items():
        keys = {line.split("=")[0].strip() for line in entry["text"].splitlines() if "=" in line}
        assert not keys & {"KSPACING", "MAGMOM"}, name
    launch = per_candidate_launch_settings(plan.record["screening_and_ranking"])
    assert launch["start_moments"] == {step: [["Si", 0.6]] for step in range(1, 6)}
    settings = LauncherSettings(spool_dir=tmp_path / "spool", search_dir=tmp_path, max_parallel=1, ranks=4,
                                environment={}, mem="4G", **launch)
    assert settings.kspacing["steps"] == {3: {"value": 0.22}, 4: {"from_step": 3}, 5: {"from_step": 4}}
    # Q5: a later step whose gap check did not complete runs at the first step's value.
    assert settings.kspacing["not_completed_kspacing"] == 0.22
    assert "runs at 0.22" in rules["kspacing"]["on_missing_gap"]
    # The checks run to completion: v1.11.0 (feb3628) had check_timeout_seconds = 600.
    assert not hasattr(settings, "check_timeout_seconds")
    assert settings.corrections["steps"] == frozenset({3, 4, 5})


@pytest.mark.parametrize("rule, message", [
    ({"steps": {}}, "names no step"),
    ({"steps": {"3": {"value": 0}}}, "positive"),
    ({"steps": {"4": {"from_step": 2}}}, "must be a value or come from step 3"),
    ({"steps": {"4": {"from_step": 3}}}, "which has none"),
    ({"steps": {"x": {"value": 0.22}}}, ""),
])
def test_a_malformed_kspacing_rule_is_refused(rule, message):
    with pytest.raises(ValueError, match=message):
        _kspacing_rule(rule)


def test_a_malformed_correction_rule_is_refused():
    with pytest.raises(ValueError, match="max_corrections"):
        _correction_rule({"steps": [5], "max_corrections": 0})


# -- the mesh: kspacing_check -------------------------------------------------------------


def _maker_kspacing(maker: str, prev_dir: Path) -> float:
    """What atomate2's own MP24 maker writes, with the same previous directory."""

    from atomate2.vasp.jobs import mp

    generator = getattr(mp, maker)().input_set_generator
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generator.get_input_set(prev_dir=prev_dir, potcar_spec=True).incar["KSPACING"]


@pytest.mark.parametrize("gap", [0.0, 0.5, 1.0, 3.0, 6.0])
def test_the_kspacing_check_equals_atomate2s_mp24_makers(tmp_path, gap):
    folder = tmp_path / "CalcFold1"
    _finished_run(folder, gap=gap, step=3)
    after_3 = kspacing_check.next_step_kspacing(folder, 4)
    after_4 = kspacing_check.next_step_kspacing(folder, 5)
    assert after_3["status"] == after_4["status"] == "computed"
    assert after_3["kspacing"] == pytest.approx(_maker_kspacing("MP24RelaxMaker", folder), abs=0)
    assert after_4["kspacing"] == pytest.approx(_maker_kspacing("MP24StaticMaker", folder), abs=0)
    assert after_3["bandgap_ev"] == pytest.approx(gap)
    assert (after_3["kspacing"] == 0.22) is (gap == 0.0)


def test_the_kspacing_check_reads_only_the_runs_own_files(tmp_path):
    """A withheld OUTCAR of an earlier candidate (``max(glob('OUTCAR*'))`` in pymatgen) is never read."""

    folder = tmp_path / "CalcFold1"
    _finished_run(folder, gap=1.0, step=3)
    clean = kspacing_check.next_step_kspacing(folder, 4)
    stale = (folder / "OUTCAR").read_text().replace(" E-fermi :   -0.5000", " E-fermi :    2.0000")
    assert stale != (folder / "OUTCAR").read_text()
    (folder / "OUTCAR.bmd_invalid.earlier").write_text(stale)
    assert kspacing_check.next_step_kspacing(folder, 4) == clean


def test_a_run_without_its_outputs_gives_no_kspacing(tmp_path):
    folder = tmp_path / "CalcFold1"
    _finished_run(folder, gap=1.0, step=3)
    (folder / "OUTCAR").unlink()
    assert kspacing_check.next_step_kspacing(folder, 4) == {"status": "unreadable_previous_run",
                                                           "error": "OUTCAR is missing"}
    with pytest.raises(ValueError):
        kspacing_check.next_step_kspacing(folder, 3)


# -- the mesh: the launcher's per-candidate KSPACING ----------------------------------------


def _step_folder(tmp_path, incar="STEP = 4\nISPIN = 2\n") -> Path:
    folder = tmp_path / "CalcFold1"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "INCAR").write_text(incar)
    (folder / "POSCAR").write_text(SI_POSCAR)
    (folder / "KPOINTS").write_text("USPEX mesh\n0\nGamma\n2 2 2\n")
    return folder


def test_the_first_mp24_step_gets_022_and_uspexs_kpoints_is_set_aside(tmp_path):
    folder = _step_folder(tmp_path)
    (folder / "bmd_kspacing_step4.json").write_text('{"stale": true}')
    decision = complete_candidate_kspacing(folder, 3, {"value": 0.22}, not_completed_kspacing=0.22)
    assert (folder / "INCAR").read_text().endswith("KSPACING = 0.22\n")
    assert not (folder / "KPOINTS").exists()
    assert (folder / KPOINTS_SET_ASIDE).read_text().startswith("USPEX mesh")
    assert decision["kpoints_set_aside"]["renamed_to"] == KPOINTS_SET_ASIDE
    assert decision["records_cleared"] == ["bmd_kspacing_step4.json"]


def test_a_later_step_takes_the_record_the_previous_step_left(tmp_path):
    folder = _step_folder(tmp_path)
    _finished_run(folder, gap=1.0, step=3)
    command = [sys.executable]
    record = next_step_kspacing_record(folder, 4, module="backend.structure_search.bridge.kspacing_check",
                                       request_id="req-3", command=command)
    assert record["status"] == "computed" and record["from_request"] == "req-3"
    decision = complete_candidate_kspacing(folder, 4, {"from_step": 3}, not_completed_kspacing=0.22)
    assert decision["kspacing"] == record["kspacing"] and "check" not in decision
    assert decision["line"] in (folder / "INCAR").read_text()
    assert not list(folder.glob("bmd_kspacing_step*.json"))


@pytest.mark.parametrize("record", [
    None,
    {"status": "unreadable_previous_run", "for_step": 4},
    {"status": "computed", "for_step": 5, "kspacing": 0.3},
    {"status": "computed", "for_step": 4, "kspacing": 0},
])
def test_a_step_without_a_usable_record_runs_at_022_with_the_fallback_recorded(tmp_path, record):
    # Q5 (Lee Burton, 28 Dec 2026). History: up to v1.11.0 (feb3628) this was
    # test_a_step_without_a_usable_record_is_refused_and_stale_records_go: the step was
    # refused (CandidateIncarError, status 126) and its INCAR and KPOINTS left as they were.
    folder = _step_folder(tmp_path)
    if record is not None:
        (folder / "bmd_kspacing_step4.json").write_text(json.dumps(record))
    decision = complete_candidate_kspacing(folder, 4, {"from_step": 3}, not_completed_kspacing=0.22)
    assert decision["kspacing"] == 0.22
    assert decision["source"] == "gap check not_completed: MP24's mesh without a previous gap"
    assert decision["check"]["status"] == "not_completed" and decision["check"]["reason"]
    assert decision.get("record") == record
    assert (folder / "INCAR").read_text().endswith("KSPACING = 0.22\n")
    assert not (folder / "KPOINTS").exists() and (folder / KPOINTS_SET_ASIDE).exists()
    assert not list(folder.glob("bmd_kspacing_step*.json"))


def test_an_incar_that_already_sets_kspacing_is_refused(tmp_path):
    folder = _step_folder(tmp_path, incar="STEP = 3\nKSPACING = 0.5\n")
    with pytest.raises(CandidateIncarError, match="already sets KSPACING"):
        complete_candidate_kspacing(folder, 3, {"value": 0.22}, not_completed_kspacing=0.22)


# -- Custodian's corrections: custodian_check ------------------------------------------------


def test_the_search_handlers_are_a_filtered_view_of_bmds_custodian_list():
    from backend.calculations.custodian_policy import bmd_custodian_handlers

    names = [f"{type(h).__module__}.{type(h).__qualname__}" for h in bmd_custodian_handlers()]
    handlers = custodian_check.search_handlers("/abs/vasp.log")
    found = [f"{type(h).__module__}.{type(h).__qualname__}" for h in handlers]
    assert found == [name for name in names if name in incar_policy.CORRECTION_HANDLERS]
    assert handlers[0].errors_subset_to_catch == ["tet", "dentet"]
    assert handlers[0].output_filename == "/abs/vasp.log"


def test_no_message_and_a_gap_means_no_correction(tmp_path):
    folder = tmp_path / "CalcFold1"
    log = _finished_run(folder, gap=1.0)
    result = custodian_check.check_and_correct(folder, str(log), {})
    assert result["status"] == "checked" and result["corrections"] == [] and result["backups"] == []
    assert _incar(folder)["KSPACING"] == 0.44


def test_tet_falls_back_to_gaussian_smearing_with_a_backup(tmp_path):
    folder = tmp_path / "CalcFold1"
    log = _finished_run(folder, gap=1.0, messages=(TET,))
    result = custodian_check.check_and_correct(folder, str(log), {})
    assert [row["errors"] for row in result["corrections"]] == [["tet"]]
    assert _incar(folder)["ISMEAR"] == 0 and _incar(folder)["SIGMA"] == 0.05
    (backup,) = result["backups"]
    with tarfile.open(folder / backup["file"]) as tar:
        names = {Path(name).name for name in tar.getnames()}
    assert {"INCAR", "OUTCAR", "vasprun.xml", "CONTCAR", log.name} <= names


def test_dentet_follows_custodians_own_sequence_across_reruns(tmp_path):
    """Three DENTET runs: the state carried between child processes gives what one Custodian does."""

    from custodian.vasp.handlers import VaspErrorHandler

    ours, theirs = tmp_path / "ours" / "CalcFold1", tmp_path / "theirs" / "CalcFold1"
    reference = VaspErrorHandler(output_filename="", errors_subset_to_catch=["tet", "dentet"])
    state, kspacings = {}, []
    for _ in range(3):
        log = _finished_run(ours, gap=1.0, messages=("DENTET",))
        result = custodian_check.check_and_correct(ours, str(log), state)
        state = result["state"]
        reference.output_filename = str(_finished_run(theirs, gap=1.0, messages=("DENTET",)))
        assert reference.check(directory=str(theirs))
        expected = reference.correct(directory=str(theirs))
        assert result["corrections"] == [{"handler": "custodian.vasp.handlers.VaspErrorHandler",
                                          "errors": expected["errors"], "actions": expected["actions"]}]
        assert _incar(ours) == _incar(theirs)
        kspacings.append(_incar(ours)["KSPACING"])
    assert kspacings[0] < 0.44 and kspacings[1] < kspacings[0] and kspacings[2] == kspacings[1]
    assert _incar(ours)["ISMEAR"] == 0 and _incar(ours)["SIGMA"] == 0.05
    assert state["custodian.vasp.handlers.VaspErrorHandler"]["error_count"]["dentet"] == 3


def test_a_metal_on_a_semiconductor_mesh_is_rerun_at_022(tmp_path):
    folder = tmp_path / "CalcFold1"
    log = _finished_run(folder, gap=0.0, kspacing=0.44)
    result = custodian_check.check_and_correct(folder, str(log), {})
    assert [row["errors"] for row in result["corrections"]] == [["ScanMetal"]]
    assert _incar(folder)["KSPACING"] == 0.22
    folder = tmp_path / "CalcFold2"
    log = _finished_run(folder, gap=0.0, kspacing=0.22)
    assert custodian_check.check_and_correct(folder, str(log), {})["corrections"] == []


def test_every_firing_handler_is_corrected_in_one_pass_in_custodians_order(tmp_path):
    folder = tmp_path / "CalcFold1"
    log = _finished_run(folder, gap=0.0, kspacing=0.44, messages=(TET,))
    result = custodian_check.check_and_correct(folder, str(log), {})
    assert [row["handler"].rsplit(".", 1)[1] for row in result["corrections"]] == [
        "VaspErrorHandler", "KspacingMetalHandler"]
    assert len(result["backups"]) == 2
    assert _incar(folder)["ISMEAR"] == 0 and _incar(folder)["KSPACING"] == 0.22


# -- through the real bridge with fake VASP (Linux) ---------------------------------------------


def _rig(tmp_path, control):
    from test_structure_search_bridge_end_to_end_fake import Rig

    return Rig(tmp_path, control={"sleep": 0.05, **control})


def _specific(tmp_path, plan) -> Path:
    specific = tmp_path / "Specific"
    specific.mkdir()
    for name, entry in plan.record["incar_files"].items():
        (specific / name).write_text(entry["text"])
    return specific


def _search(tmp_path, plan, control, *, structures=1, **settings):
    from test_structure_search_bridge_end_to_end_fake import BRIDGE

    rig = _rig(tmp_path / "rig", control)
    launch = per_candidate_launch_settings(plan.record["screening_and_ranking"])
    status = run_search(
        [sys.executable, str(BRIDGE_FIXTURES / "fake_uspex.py"), "--search-dir", str(rig.search),
         "--bridge", BRIDGE, "--structures", str(structures), "--steps", "5", "--parallel", "1",
         "--specific", str(_specific(tmp_path, plan))],
        rig.bridge_environment(), rig.search, rig.settings(max_parallel=1, **launch, **settings),
        master_log=rig.root / "master.log",
    )
    assert status == 0, (rig.root / "master.log").read_text()
    return rig, json.loads((rig.search / "fake_uspex_results.json").read_text())


def _runs(rig, key):
    return sorted((run for run in rig.srun_records() if run["key"] == key), key=lambda run: run["start"])


def _value(incar: str, key: str):
    for line in incar.splitlines():
        name, _, value = line.partition("=")
        if name.strip().upper() == key:
            return value.strip()
    return None


def test_every_mp24_step_runs_on_its_candidates_own_mesh(tmp_path, plan):
    rig, results = _search(tmp_path, plan, {"gap": {"*": 1.0}})
    (result,) = results.values()
    assert result["exit_codes"] == [0] * 5
    meshes = {step: _value(_runs(rig, f"CalcFold1:{step}")[0]["incar"], "KSPACING") for step in range(1, 6)}
    assert meshes[1] is None and meshes[2] is None and meshes[3] == "0.22"
    assert float(meshes[4]) == float(meshes[5]) > 0.22
    for step in range(1, 6):
        assert _value(_runs(rig, f"CalcFold1:{step}")[0]["incar"], "MAGMOM") == "0.6"
    records = [json.loads(p.read_text()) for p in (rig.search / "bmd_evidence" / "steps").glob("*/record.json")]
    by_step = {record["step"]: record for record in records}
    assert by_step[3]["launch"]["kspacing_decision"]["kspacing"] == 0.22
    assert by_step[3]["launch"]["next_kspacing"]["kspacing"] == float(meshes[4])
    assert by_step[4]["launch"]["kspacing_decision"]["record"]["bandgap_ev"] == pytest.approx(1.0)
    assert by_step[5]["final_relaxed_structure"] is True
    for step, record in by_step.items():  # each run of steps 3-5 was checked once and nothing fired
        passes = record["launch"].get("corrections", [])
        assert [(entry["run"], entry["status"], entry["corrections"]) for entry in passes] == (
            [(1, "checked", [])] if step >= 3 else [])
    assert not list((rig.search / "CalcFold1").glob("bmd_kspacing_step*.json"))


def test_a_metal_found_at_step_4_is_rerun_at_022_and_both_runs_are_kept(tmp_path, plan):
    rig, results = _search(tmp_path, plan, {"gap": {"*": 1.0, "CalcFold1:4": 0.0}})
    (result,) = results.values()
    assert result["exit_codes"] == [0] * 5
    first, second = _runs(rig, "CalcFold1:4")
    assert float(_value(first["incar"], "KSPACING")) > 0.22 and float(_value(second["incar"], "KSPACING")) == 0.22
    entries = [json.loads(line) for line in (rig.search / "CalcFold1" / CORRECTIONS_RECORD_FILE).read_text().splitlines()]
    step4 = [entry for entry in entries if entry["step"] == 4]
    assert [entry["run"] for entry in step4] == [1, 2]
    assert [row["errors"] for row in step4[0]["corrections"]] == [["ScanMetal"]] and step4[1]["corrections"] == []
    (backup,) = step4[0]["backups"]
    assert Path(backup["archived_to"]).parent.parent.parent.name == CORRECTIONS_ARCHIVE_DIR
    # Step 5 takes its mesh from step 4's final run: a metal.
    assert _value(_runs(rig, "CalcFold1:5")[0]["incar"], "KSPACING") == "0.22"


def test_dentet_reruns_step_5_on_custodians_sequence(tmp_path, plan):
    rig, results = _search(tmp_path, plan, {"gap": {"*": 1.0},
                                            "messages": {"CalcFold1:5": [["DENTET"], ["DENTET"], ["DENTET"]]}})
    (result,) = results.values()
    assert result["exit_codes"] == [0] * 5
    runs = _runs(rig, "CalcFold1:5")
    assert len(runs) == 4
    meshes = [float(_value(run["incar"], "KSPACING")) for run in runs]
    assert meshes[1] < meshes[0] and meshes[2] < meshes[1] and meshes[3] == meshes[2]
    assert _value(runs[3]["incar"], "ISMEAR") == "0"


def test_a_step_that_reaches_custodians_maximum_is_failed_and_withheld(tmp_path, plan):
    rig, results = _search(tmp_path, plan, {"gap": {"*": 1.0}, "messages": {"CalcFold1:5": [[TET]] * 9}})
    (result,) = results.values()
    assert result["exit_codes"] == [0, 0, 0, 0, EXIT_CORRECTIONS_FAILED]
    assert len(_runs(rig, "CalcFold1:5")) == 5
    assert not (rig.search / "CalcFold1" / "OUTCAR").exists()
    records = [json.loads(p.read_text()) for p in (rig.search / "bmd_evidence" / "steps").glob("*/record.json")]
    (step5,) = [record for record in records if record["step"] == 5]
    assert step5["launch"]["status"] == EXIT_CORRECTIONS_FAILED and step5["final_relaxed_structure"] is False
    assert "maximum of 5 corrections" in step5["launch"]["reason"]


def test_a_step_that_reaches_custodians_maximum_is_withheld_with_step_validity_off(tmp_path, plan):
    # The pilot path (--no-step-validity) judges no step, but a step Custodian could not complete
    # (status 125) never counts: USPEX must not read its OUTCAR or CONTCAR.
    rig, results = _search(tmp_path, plan, {"gap": {"*": 1.0}, "messages": {"CalcFold1:5": [[TET]] * 9}},
                           step_validity=False)
    (result,) = results.values()
    assert result["exit_codes"] == [0, 0, 0, 0, EXIT_CORRECTIONS_FAILED]
    calcfold = rig.search / "CalcFold1"
    assert not (calcfold / "OUTCAR").exists() and not (calcfold / "CONTCAR").exists()
    (verdict,) = [json.loads(line) for line in (calcfold / "bmd_step_validity.jsonl").read_text().splitlines()]
    assert "maximum of 5 corrections" in verdict["corrections_failed"]
    assert {entry["name"] for entry in verdict["files"] if entry.get("withheld_as")} >= {"OUTCAR", "CONTCAR"}


# A check child (Custodian's or the KSPACING check) that takes its time: it records when it started
# and ended, and then reports what CHECK_REPORT says.
SLOW_CHECK = """import json, pathlib, sys, time
marks = pathlib.Path(sys.argv[1])
(marks / "check_started").write_text(str(time.time()))
time.sleep(float(sys.argv[2]))
(marks / "check_ended").write_text(str(time.time()))
print(json.dumps({REPORT}))
"""
NOTHING_FIRED = {"status": "checked", "corrections": [], "state": {}, "backups": []}
ONE_CORRECTION = {"status": "checked", "corrections": [{"handler": "custodian.vasp.handlers.VaspErrorHandler",
                                                        "errors": ["tet"], "actions": [{"dict": "INCAR"}]}],
                  "state": {}, "backups": []}


def _launcher_with_a_slow_check(tmp_path, control, report, seconds, **settings):
    from test_structure_search_bridge_end_to_end_fake import Rig

    rig = Rig(tmp_path / "rig", control=control)
    script = tmp_path / "slow_check.py"
    script.write_text(SLOW_CHECK.replace("{REPORT}", repr(report)))
    rule = _correction_rule({"steps": [1], "max_corrections": 5})
    event = rig.start_launcher_thread(rig.settings(
        corrections=rule, check_python=[sys.executable, str(script), str(tmp_path), str(seconds)], **settings))
    return rig, event


def _request_id(rig, calcfold: str) -> str:
    rig.wait_for(lambda: any(entry["event"] == "started_step" and entry["calcfold"].endswith(calcfold)
                             for entry in rig.journal()))
    return next(entry["id"] for entry in rig.journal()
                if entry["event"] == "started_step" and entry["calcfold"].endswith(calcfold))


def _cancel(rig, request_id: str, status: int) -> None:
    """Write the cancel file a bridge writes when it gives up (bmd_bridge.sh give_up).

    The tests use 143, a bridge stopped by a signal. Up to v1.11.0 (feb3628) they used 124,
    the bridge's per-step timeout, removed with that limit (item 2).
    """
    from backend.structure_search.bridge import protocol

    (rig.spool / protocol.CANCEL_DIR / request_id).write_text(f"status={status}\n")


def _ended(pid: int) -> bool:
    """True once ``pid`` has exited (gone, or a zombie its parent has not collected yet)."""

    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return True
    return stat.rsplit(")", 1)[1].split()[0] in ("Z", "X")


def test_a_cancel_for_another_step_is_acted_on_during_a_slow_check(tmp_path):
    # CalcFold1's step 1 finishes and is checked for 8 s; CalcFold2's step 1 runs on. A cancel for
    # CalcFold2 during that check is acted on at once: its step is stopped and killed, not 8 s later.
    rig, event = _launcher_with_a_slow_check(tmp_path, {"sleep": 0.05, "ignore_term": ["CalcFold2:1"]},
                                             NOTHING_FIRED, 8, kill_grace_seconds=0.5)
    first = rig.start_bridge(rig.calcfold("CalcFold1"))
    second = rig.start_bridge(rig.calcfold("CalcFold2"))
    other = _request_id(rig, "CalcFold2")
    rig.wait_for(lambda: (tmp_path / "check_started").exists())
    _cancel(rig, other, 143)
    # CalcFold2's fake VASP ignores SIGTERM, so it ends only by the SIGKILL escalation.
    # Killed, it stays a zombie until the loop collects it after the check, so its state is read.
    (pid,) = [record["pid"] for record in rig.srun_records() if record["key"] == "CalcFold2:1"]
    rig.wait_for(lambda: _ended(pid), timeout=5)
    assert not (tmp_path / "check_ended").exists()  # still checking CalcFold1 when CalcFold2 was killed
    assert any(entry["event"] == "cancel" and entry["id"] == other for entry in rig.journal())
    first.communicate(timeout=30)
    second.communicate(timeout=30)
    assert first.returncode == 0 and second.returncode == 143
    rig.join(event)
    assert rig.done(other)["status"] == "143"


def test_a_step_cancelled_while_it_is_checked_is_not_run_again(tmp_path):
    rig, event = _launcher_with_a_slow_check(tmp_path, {"sleep": 0.05}, ONE_CORRECTION, 4)
    bridge = rig.start_bridge(rig.calcfold("CalcFold1"))
    request_id = _request_id(rig, "CalcFold1")
    rig.wait_for(lambda: (tmp_path / "check_started").exists())
    _cancel(rig, request_id, 143)
    bridge.communicate(timeout=30)
    assert bridge.returncode == 143
    rig.join(event)
    assert len([record for record in rig.srun_records() if record["key"] == "CalcFold1:1"]) == 1
    assert rig.done(request_id)["status"] == "143"
    assert [entry["event"] for entry in rig.journal() if entry["event"] in ("cancel", "rerun_step")] == ["cancel"]


def test_a_step_3_without_a_readable_gap_runs_step_4_at_022_with_the_fallback_recorded(tmp_path, plan):
    # Q5 (Lee Burton, 28 Dec 2026). History: up to v1.11.0 (feb3628) this was
    # test_a_step_3_without_a_readable_gap_refuses_step_4 (exit codes [0, 0, 0, 126], no run).
    rig, results = _search(tmp_path, plan, {"gap": {"*": 1.0, "CalcFold1:3": None}})
    (result,) = results.values()
    assert result["exit_codes"] == [0] * 5
    (run,) = _runs(rig, "CalcFold1:4")
    assert _value(run["incar"], "KSPACING") == "0.22"
    records = [json.loads(p.read_text()) for p in (rig.search / "bmd_evidence" / "steps").glob("*/record.json")]
    (step4,) = [record for record in records if record["step"] == 4]
    decision = step4["launch"]["kspacing_decision"]
    assert decision["kspacing"] == 0.22 and decision["check"]["status"] == "not_completed"
    assert CANDIDATE_INCAR_REFUSED == 126  # still the status of an INCAR that cannot be completed


# A Custodian check child that crashes (exits without a report).
CRASHING_CHECK = """import sys
sys.exit(3)
"""


def test_a_custodian_check_that_does_not_complete_is_recorded_and_the_step_keeps_its_outputs(tmp_path):
    # Q5 (Lee Burton, 28 Dec 2026): no correction, no withholding; the step finishes on VASP's
    # own status. Up to v1.11.0 (feb3628) this ended the step with status 125, outputs withheld.
    from test_structure_search_bridge_end_to_end_fake import Rig

    rig = Rig(tmp_path / "rig", control={"sleep": 0.05})
    script = tmp_path / "crashing_check.py"
    script.write_text(CRASHING_CHECK)
    rule = _correction_rule({"steps": [1], "max_corrections": 5})
    event = rig.start_launcher_thread(rig.settings(corrections=rule, check_python=[sys.executable, str(script)]))
    bridge = rig.start_bridge(rig.calcfold("CalcFold1"))
    bridge.communicate(timeout=60)
    assert bridge.returncode == 0
    rig.join(event)
    calcfold = rig.search / "CalcFold1"
    assert (calcfold / "OUTCAR").exists() and (calcfold / "CONTCAR").exists()
    (entry,) = [json.loads(line) for line in (calcfold / CORRECTIONS_RECORD_FILE).read_text().splitlines()]
    assert entry["status"] == "not_completed" and "did not complete" in entry["error"]
    assert "corrections" not in entry or entry["corrections"] == []
    assert len(_runs(rig, "CalcFold1:1")) == 1
