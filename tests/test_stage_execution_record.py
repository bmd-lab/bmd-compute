"""What each stage ran with: executed INCAR values and Custodian's corrections.

r2SCAN spec section 2.7 (accepted correction, 27 Dec 2026): Custodian's
VaspErrorHandler catches VASP's "Tetrahedron method fails (number of k-points
< 4)" error and reruns the stage with ISMEAR = 0, SIGMA = 0.05, so the run
record must show it. These tests cover the stage-execution record the remote
result parser builds beside the stage directories, the directories the results
location hands it, and the results page.
"""

from __future__ import annotations

import gzip
import json

import pytest

from backend import remote_result_parser as parser
from backend import results
from backend.calculations.models import StageSpec, StageType, Theory, WorkflowSpec


TET_CORRECTION = {
    "errors": ["tet"],
    "actions": [{"dict": "INCAR", "action": {"_set": {"ISMEAR": 0, "SIGMA": 0.05}}}],
    "handler": {"@module": "custodian.vasp.handlers", "@class": "VaspErrorHandler", "output_filename": "vasp.out"},
}
KSPACING_CORRECTION = {
    "errors": ["ScanMetal"],
    "actions": [{"dict": "INCAR", "action": {"_set": {"KSPACING": 0.22}}}],
    "handler": {"@module": "custodian.vasp.handlers", "@class": "KspacingMetalHandler"},
}


def _custodian_log(*runs):
    return json.dumps([{"job": {"@class": "VaspJob"}, "corrections": list(corrections)} for corrections in runs])


def _stage(tmp_path, name, *, incar, custodian=None, kpoints=None, gzipped=False):
    directory = tmp_path / name
    directory.mkdir()
    files = {"INCAR": incar}
    if custodian is not None:
        files["custodian.json"] = custodian
    if kpoints is not None:
        files["KPOINTS"] = kpoints
    for filename, text in files.items():
        if gzipped:
            (directory / f"{filename}.gz").write_bytes(gzip.compress(text.encode()))
        else:
            (directory / filename).write_bytes(text.encode())
    return directory


def _payload(entries):
    """The stage-execution record the results assemble from each stage's section."""

    return parser.stage_execution_summary([parser.stage_execution_record(entry) for entry in entries])


def test_a_tetrahedron_correction_is_recorded_with_the_values_the_stage_ended_with(tmp_path):
    # The INCAR as Custodian left it: the tetrahedron method replaced.
    static = _stage(
        tmp_path,
        "stage_03",
        incar="ENCUT = 680\nKSPACING = 0.5\nISMEAR = 0\nSIGMA = 0.05\n",
        custodian=_custodian_log([TET_CORRECTION]),
        gzipped=True,
    )
    payload = _payload(
        [{"stage": 3, "name": "stage_03", "stage_type": "static", "directory": str(static)}]
    )

    # Version 2 adds each stage's outcome (28 Dec 2026; v1.11.0, feb3628, wrote 1).
    assert payload["schema"] == parser.STAGE_EXECUTION_SCHEMA and payload["schema_version"] == 3
    assert payload["correction_count"] == 1 and payload["stages_with_corrections"] == [3]
    stage = payload["stages"][0]
    assert stage["status"] == "available"
    assert stage["incar"]["values"] == {"ENCUT": 680, "KSPACING": 0.5, "ISMEAR": 0, "SIGMA": 0.05}
    assert stage["incar"]["file"] == "INCAR.gz"
    correction = stage["custodian"]["corrections"][0]
    assert correction == {
        "run": 1,
        "handler": "VaspErrorHandler",
        "errors": ["tet"],
        "actions": [{"dict": "INCAR", "action": {"_set": {"ISMEAR": 0, "SIGMA": 0.05}}}],
    }


def test_every_stage_is_listed_and_corrections_are_counted_per_run(tmp_path):
    relax = _stage(tmp_path, "stage_01", incar="ENCUT = 680\nKSPACING = 0.22\nISMEAR = 0\nSIGMA = 0.05\n",
                   custodian=_custodian_log([]))
    relax_2 = _stage(tmp_path, "stage_02", incar="ENCUT = 680\nKSPACING = 0.22\nISMEAR = 0\nSIGMA = 0.05\n",
                     custodian=_custodian_log([KSPACING_CORRECTION], [TET_CORRECTION]))
    payload = _payload(
        [
            {"stage": 1, "name": "stage_01", "stage_type": "relax", "directory": str(relax)},
            {"stage": 2, "name": "stage_02", "stage_type": "relax", "directory": str(relax_2)},
        ]
    )
    assert [stage["stage"] for stage in payload["stages"]] == [1, 2]
    assert payload["stages"][0]["custodian"]["correction_count"] == 0
    second = payload["stages"][1]["custodian"]
    assert second["runs"] == 2 and second["correction_count"] == 2
    assert [(c["run"], c["handler"]) for c in second["corrections"]] == [
        (1, "KspacingMetalHandler"),
        (2, "VaspErrorHandler"),
    ]
    assert payload["correction_count"] == 2 and payload["stages_with_corrections"] == [2]


def test_a_kpoints_file_is_reported_and_preferred_over_kspacing(tmp_path):
    kpoints = "Automatic\n0\nGamma\n4 4 4\n"
    pbe = _stage(tmp_path, "relax_01", incar="ENCUT = 520\nISMEAR = 0\nSIGMA = 0.2\n", custodian=_custodian_log([]),
                 kpoints=kpoints)
    both = _stage(tmp_path, "relax_02", incar="ENCUT = 520\nKSPACING = 0.3\nISMEAR = 0\nSIGMA = 0.2\n",
                  custodian=_custodian_log([]), kpoints=kpoints)
    payload = _payload(
        [
            {"stage": 1, "name": "relax_01", "stage_type": "relax", "directory": str(pbe)},
            {"stage": 2, "name": "relax_02", "stage_type": "relax", "directory": str(both)},
        ]
    )
    first, second = (stage["incar"] for stage in payload["stages"])
    assert first["values"]["KSPACING"] is None
    assert first["kpoints"] == {"status": "available", "style": "Gamma", "mesh": [4, 4, 4]}
    assert "note" not in first["kpoints"]
    assert second["kpoints"]["mesh"] == [4, 4, 4] and "instead of KSPACING" in second["kpoints"]["note"]


def test_missing_files_and_directories_are_stated_not_guessed(tmp_path):
    no_log = _stage(tmp_path, "stage_01", incar="ENCUT = 680\n")
    payload = _payload(
        [
            {"stage": 1, "name": "stage_01", "stage_type": "relax", "directory": str(no_log)},
            {"stage": 2, "name": "stage_02", "stage_type": "static", "directory": str(tmp_path / "absent")},
            {"stage": 3, "name": "stage_03", "stage_type": "phonon_forces", "directory": str(tmp_path)},
        ]
    )
    first, second, third = payload["stages"]
    assert first["custodian"] == {"status": "unavailable", "reason": "custodian.json not found in the stage directory"}
    assert second == {"stage": 2, "name": "stage_02", "stage_type": "static", "status": "unavailable",
                      "reason": "stage directory not found"}
    assert third["status"] == "not_read" and "displacement" in third["reason"]
    assert payload["correction_count"] == 0 and payload["stages_with_corrections"] == []


def test_an_unreadable_custodian_log_is_reported(tmp_path):
    stage = _stage(tmp_path, "stage_01", incar="ENCUT = 680\n", custodian="{not json")
    record = parser.stage_execution_record({"stage": 1, "name": "stage_01", "stage_type": "relax",
                                            "directory": str(stage)})
    assert record["custodian"]["status"] == "unreadable"


def test_no_stage_directories_means_no_record():
    assert parser.stage_execution_summary(None) is None
    assert parser.stage_execution_summary([]) is None


def _relaxed_energy():
    return WorkflowSpec(
        [StageSpec(StageType.RELAX, Theory.PBE), StageSpec(StageType.RELAX, Theory.PBE),
         StageSpec(StageType.STATIC, Theory.PBE)]
    )


def test_the_results_location_lists_every_stage_directory_in_order():
    workflow = _relaxed_energy()
    entries = results.stage_execution_directories(
        "/bmd/runs/r1/",
        {"paths": {"stage_dirs": {"stage_02": "/elsewhere/stage_02"}}},
        workflow,
    )
    assert entries == [
        {"stage": 1, "name": "stage_01", "stage_type": "relax", "directory": "/bmd/runs/r1/stage_01"},
        {"stage": 2, "name": "stage_02", "stage_type": "relax", "directory": "/elsewhere/stage_02"},
        {"stage": 3, "name": "stage_03", "stage_type": "static", "directory": "/bmd/runs/r1/stage_03"},
    ]


def test_a_one_stage_workflow_runs_in_the_result_directory():
    workflow = WorkflowSpec([StageSpec(StageType.STATIC, Theory.PBE)])
    assert results.stage_execution_directories("/bmd/runs/r1", {}, workflow, single_stage_dir="/bmd/runs/r1") == [
        {"stage": 1, "name": None, "stage_type": "static", "directory": "/bmd/runs/r1"}
    ]
    assert results.stage_execution_directories("/bmd/runs/r1", {}, None) == []


def test_the_remote_parser_context_carries_the_stage_directories():
    entries = [{"stage": 1, "name": None, "stage_type": "static", "directory": "/bmd/runs/r1"}]
    context = results.remote_result_parser_context(
        {"slurm_state": "COMPLETED", parser.STAGE_DIRECTORIES_CONTEXT_KEY: entries}
    )
    assert context[parser.STAGE_DIRECTORIES_CONTEXT_KEY] == entries
    assert parser.STAGE_DIRECTORIES_CONTEXT_KEY not in results.remote_result_parser_context({"slurm_state": "X"})


def test_the_results_page_shows_the_correction():
    from tests.test_geometry_convergence_records import _render_results

    execution = {
        "schema": parser.STAGE_EXECUTION_SCHEMA,
        "schema_version": 1,
        "correction_count": 1,
        "stages_with_corrections": [3],
        "stages": [
            {"stage": 3, "name": "stage_03", "stage_type": "static", "status": "available",
             "incar": {"status": "available", "values": {"ENCUT": 680, "KSPACING": 0.5, "ISMEAR": 0, "SIGMA": 0.05}},
             "custodian": {"status": "available", "runs": 2, "correction_count": 1,
                           "corrections": [{"run": 1, "handler": "VaspErrorHandler", "errors": ["tet"],
                                            "actions": TET_CORRECTION["actions"]}]}},
        ],
    }
    html = _render_results({"stage_execution": execution})
    assert 'data-stage-execution-corrections="1"' in html
    assert "1 run-time correction by Custodian (stage 3)" in html
    assert 'data-stage-execution-correction="VaspErrorHandler"' in html
    assert "VaspErrorHandler: tet" in html and "KSPACING 0.5" in html


def test_a_run_without_corrections_says_so():
    from tests.test_geometry_convergence_records import _render_results

    execution = {"correction_count": 0, "stages_with_corrections": [], "stages": [
        {"stage": 1, "name": None, "stage_type": "static", "status": "available",
         "incar": {"status": "available", "values": {"ENCUT": 620, "KSPACING": None, "ISMEAR": -5, "SIGMA": 0.05},
                   "kpoints": {"status": "available", "style": "Gamma", "mesh": [8, 8, 8]}},
         "custodian": {"status": "available", "runs": 1, "correction_count": 0, "corrections": []}}]}
    html = _render_results({"stage_execution": execution})
    assert "no run-time corrections" in html and "Gamma 8 x 8 x 8" in html


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_values_are_not_emitted(value):
    assert parser._json_scalar(value) is None


def test_remote_parsing_hands_the_parser_every_stage_directory():
    from tests.test_results import (
        RUN_DIR,
        RemoteParserRunner,
        json_context_from_remote_source,
        monitoring_success,
        submission_spec,
    )

    results.clear_results_cache()
    workflow = _relaxed_energy()
    spec = {**submission_spec, "flow_spec": {"workflow_spec": workflow.to_dict()}}
    runner = RemoteParserRunner()
    results.load_results_for_ended_job(monitoring_success, submission_spec=spec, runner_factory=lambda: runner)
    context = json_context_from_remote_source(runner.source)
    assert [entry["directory"] for entry in context[parser.STAGE_DIRECTORIES_CONTEXT_KEY]] == [
        f"{RUN_DIR}/stage_01",
        f"{RUN_DIR}/stage_02",
        f"{RUN_DIR}/stage_03",
    ]
    results.clear_results_cache()


# VASP's "Dimension of arrays" block, as VASP 6 writes it after the POTCAR
# headers. The count VASP's tetrahedron check uses is NKPTS, the irreducible one.
OUTCAR_DIMENSIONS = (
    " Dimension of arrays:\n"
    "   k-points           NKPTS =      3   k-points in BZ     NKDIM =      3   number of bands    NBANDS=     16\n"
    "   number of dos      NEDOS =    301   number of ions     NIONS =      2\n"
)


def _outcar(directory, *, nkpts_block=OUTCAR_DIMENSIONS, gzipped=False):
    # A long POTCAR preamble puts NKPTS well past the first few kB, as in a real
    # OUTCAR with several species.
    text = " vasp.6.4.2 18Apr23 (build Jan 01 2024) complex\n" + " POTCAR:    PAW_PBE Si 05Jan2001\n" * 2000 + nkpts_block
    if gzipped:
        (directory / "OUTCAR.gz").write_bytes(gzip.compress(text.encode()))
    else:
        (directory / "OUTCAR").write_bytes(text.encode())


@pytest.mark.parametrize("gzipped", [False, True])
def test_the_irreducible_kpoint_count_is_read_from_outcar(tmp_path, gzipped):
    static = _stage(tmp_path, "stage_03", incar="ENCUT = 680\nKSPACING = 0.5\nISMEAR = 0\nSIGMA = 0.05\n",
                    custodian=_custodian_log([TET_CORRECTION]))
    _outcar(static, gzipped=gzipped)
    record = parser.stage_execution_record({"stage": 3, "name": "stage_03", "stage_type": "static",
                                            "directory": str(static)})
    assert record["incar"]["irreducible_kpoints"] == {
        "status": "available",
        "nkpts_irreducible": 3,
        "file": "OUTCAR.gz" if gzipped else "OUTCAR",
    }


def test_a_missing_or_incomplete_outcar_is_stated_not_guessed(tmp_path):
    no_outcar = _stage(tmp_path, "stage_01", incar="ENCUT = 680\n")
    no_count = _stage(tmp_path, "stage_02", incar="ENCUT = 680\n")
    _outcar(no_count, nkpts_block="")
    first = parser.stage_execution_record({"stage": 1, "directory": str(no_outcar)})
    second = parser.stage_execution_record({"stage": 2, "directory": str(no_count)})
    assert first["incar"]["irreducible_kpoints"] == {"status": "unavailable",
                                                     "reason": "OUTCAR not found in the stage directory"}
    assert second["incar"]["irreducible_kpoints"] == {"status": "unavailable", "reason": "OUTCAR records no NKPTS"}


def test_the_results_page_shows_the_irreducible_count():
    from tests.test_geometry_convergence_records import _render_results

    execution = {"correction_count": 1, "stages_with_corrections": [3], "stages": [
        {"stage": 3, "name": "stage_03", "stage_type": "static", "status": "available",
         "incar": {"status": "available", "values": {"ENCUT": 680, "KSPACING": 0.5, "ISMEAR": 0, "SIGMA": 0.05},
                   "irreducible_kpoints": {"status": "available", "nkpts_irreducible": 3, "file": "OUTCAR"}},
         "custodian": {"status": "available", "runs": 2, "correction_count": 1,
                       "corrections": [{"run": 1, "handler": "VaspErrorHandler", "errors": ["tet"],
                                        "actions": TET_CORRECTION["actions"]}]}}]}
    html = _render_results({"stage_execution": execution})
    assert 'data-stage-execution-nkpts="3"' in html and "3 irreducible" in html
    assert "every correction Custodian recorded" in html


def test_every_correction_is_returned_and_an_old_truncated_record_still_says_so(tmp_path):
    # Audit item 16 (28 Dec 2026): no truncation (v1.11.0, feb3628: the first 50, with ``truncated``).
    many = [TET_CORRECTION] * 51
    stage = _stage(tmp_path, "stage_01", incar="ENCUT = 680\n", custodian=_custodian_log(many))
    payload = _payload([{"stage": 1, "name": "stage_01", "stage_type": "static",
                                               "directory": str(stage)}])
    custodian = payload["stages"][0]["custodian"]
    assert "truncated" not in custodian and custodian["correction_count"] == 51
    assert len(custodian["corrections"]) == 51
    # A record written by v1.11.0 keeps its note on the page (below).
    custodian = {**custodian, "corrections": custodian["corrections"][:50], "truncated": True}
    payload["stages"][0]["custodian"] = custodian

    from tests.test_geometry_convergence_records import _render_results

    html = _render_results({"stage_execution": payload})
    assert "the first 50 of 51 corrections are shown; the rest are in custodian.json" in html
    assert "every correction Custodian recorded" not in html
    assert "the first 50 per stage" in html


# Q6 of bmd-lean's KPOINT_SYMMETRY_SPEC (Lee Burton, 30 Dec 2026): record, per
# stage, the executed tags by which VASP reduces the mesh, and the POSCAR the
# last VASP run started from. Recorded only; nothing is decided from them.

SOC_INCAR = ("ENCUT = 680\nKSPACING = 0.5\nISYM = 0\nLSORBIT = .TRUE.\nLNONCOLLINEAR = .TRUE.\n"
             "MAGMOM = 0 0 1 0 0 -1\nSYMPREC = 1e-4\nKGAMMA = .FALSE.\n")
POSCAR = "Si2\n1.0\n0 2.7 2.7\n2.7 0 2.7\n2.7 2.7 0\nSi\n2\ndirect\n0 0 0\n0.25 0.25 0.25\n"


@pytest.mark.parametrize("gzipped", [False, True])
def test_the_executed_symmetry_tags_and_starting_poscar_are_recorded(tmp_path, gzipped):
    import hashlib

    stage = _stage(tmp_path, "stage_02", incar=SOC_INCAR, gzipped=gzipped)
    name = "POSCAR.gz" if gzipped else "POSCAR"
    (stage / name).write_bytes(gzip.compress(POSCAR.encode()) if gzipped else POSCAR.encode())
    record = parser.stage_execution_record({"stage": 2, "name": "stage_02", "stage_type": "static",
                                            "directory": str(stage)})
    tags = record["incar"]["symmetry_tags"]
    assert tags["ISYM"] == 0 and tags["LSORBIT"] is True and tags["LNONCOLLINEAR"] is True
    assert tags["KGAMMA"] is False and tags["SYMPREC"] == pytest.approx(1e-4)
    # As pymatgen reads it: one vector per atom in a non-collinear run.
    assert tags["MAGMOM"] == [[0, 0, 1], [0, 0, -1]]
    assert record["incar"]["starting_structure"] == {
        "status": "available", "file": name, "sha256": hashlib.sha256(POSCAR.encode()).hexdigest()}
    assert record["incar"]["values"]["KSPACING"] == 0.5


def test_tags_the_incar_does_not_set_are_null_not_defaults(tmp_path):
    stage = _stage(tmp_path, "stage_01", incar="ENCUT = 680\nKSPACING = 0.5\n")
    record = parser.stage_execution_record({"stage": 1, "directory": str(stage)})
    assert record["incar"]["symmetry_tags"] == dict.fromkeys(parser.EXECUTED_SYMMETRY_KEYS)
    assert record["incar"]["starting_structure"] == {"status": "unavailable",
                                                     "reason": "POSCAR not found in the stage directory"}


def test_the_record_is_schema_three():
    payload = parser.stage_execution_summary([{"stage": 1, "status": "unavailable", "reason": "x"}])
    assert payload["schema"] == "bmd_compute.stage_execution" and payload["schema_version"] == 3


def test_the_page_shows_the_symmetry_tags_and_still_reads_older_records():
    from tests.test_geometry_convergence_records import _render_results

    base = {"stage": 2, "name": "stage_02", "stage_type": "static", "status": "available",
            "custodian": {"status": "available", "runs": 1, "correction_count": 0, "corrections": []}}
    incar = {"status": "available", "values": {"ENCUT": 680, "KSPACING": 0.5, "ISMEAR": 0, "SIGMA": 0.05},
             "irreducible_kpoints": {"status": "available", "nkpts_irreducible": 14, "file": "OUTCAR"}}
    new = {**base, "incar": {**incar,
                             "symmetry_tags": {"ISYM": 0, "KGAMMA": None, "MAGMOM": [[0, 0, 1], [0, 0, -1]], "LSORBIT": True,
                                               "LNONCOLLINEAR": True, "SYMPREC": None},
                             "starting_structure": {"status": "available", "file": "POSCAR", "sha256": "ab" * 32}}}
    html = _render_results({"stage_execution": {"schema_version": 3, "correction_count": 0,
                                                "stages_with_corrections": [], "stages": [new]}})
    assert "data-stage-execution-symmetry" in html
    assert "ISYM 0; KGAMMA not set; MAGMOM [[0, 0, 1], [0, 0, -1]]; LSORBIT True; LNONCOLLINEAR True; SYMPREC not set" in html
    assert f'data-stage-execution-start="{"ab" * 32}"' in html and "started from POSCAR" in html
    # A version 2 record (before 30 Dec 2026) has neither field and renders as before.
    old = {**base, "incar": incar}
    html = _render_results({"stage_execution": {"schema_version": 2, "correction_count": 0,
                                                "stages_with_corrections": [], "stages": [old]}})
    assert "14 irreducible" in html
    assert "data-stage-execution-symmetry" not in html and "data-stage-execution-start" not in html


def test_a_corrupt_starting_poscar_is_unreadable_and_the_rest_of_the_record_stands(tmp_path):
    stage = _stage(tmp_path, "stage_02", incar=SOC_INCAR)
    (stage / "POSCAR.gz").write_bytes(gzip.compress(POSCAR.encode())[:20])  # truncated gzip
    _outcar(stage)
    record = parser.stage_execution_record({"stage": 2, "name": "stage_02", "stage_type": "static",
                                            "directory": str(stage)})
    start = record["incar"]["starting_structure"]
    assert start["status"] == "unreadable" and start["file"] == "POSCAR.gz" and start["reason"]
    assert record["incar"]["status"] == "available"
    assert record["incar"]["values"]["KSPACING"] == 0.5
    assert record["incar"]["symmetry_tags"]["ISYM"] == 0
    assert record["incar"]["irreducible_kpoints"]["status"] == "available"
