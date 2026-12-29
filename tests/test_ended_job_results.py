"""Results of an ended job: each finished stage, by VASP's own verdict (item 1).

Lee Burton, 28 Dec 2026: results are read for a job in any terminal SLURM
state. A stage is finished when its vasprun.xml parses completely. A finished
stage VASP did not converge returns no values, only "VASP did not converge this
stage (electronic: NELM reached / ionic: NSW reached); no result is provided",
naming the part that failed. Without a readable verdict the values are returned
with "Convergence not assessed (BMD defect): <reason>".

The remote parser prints its output in sections, flushed as each is ready; the
reader keeps the sections received before its silence limit and lists the rest
as not parsed. A partial result is never cached.
"""

from __future__ import annotations

import io
import json
import logging
import os
import socket
import sys
import types
from contextlib import contextmanager, redirect_stdout

import pytest

import test_results as result_cases
from backend import results
from backend.remote import RemoteCommandResult, RemoteRunner
from backend.remote_result_parser import RESULT_SECTION_END, RESULT_SECTION_START


RELAXED_ENERGY = {
    "stages": [
        {"stage_type": "relax", "theory": "pbe", "modifiers": [], "label": None, "options": {}},
        {"stage_type": "relax", "theory": "pbe", "modifiers": [], "label": None, "options": {}},
        {"stage_type": "static", "theory": "pbe", "modifiers": [], "label": None, "options": {}},
    ],
    "label": None,
    "recipe": "custom",
}
PHONONS = {
    "stages": [
        {"stage_type": "relax", "theory": "pbe", "modifiers": [], "label": None, "options": {}},
        {"stage_type": "phonon_forces", "theory": "pbe", "modifiers": [], "label": None, "options": {}},
    ],
    "label": None,
    "recipe": "phonons",
}


class VerdictVasprun:
    """A vasprun.xml whose text is the verdict VASP gave: converged, electronic, ionic, unknown or truncated."""

    def __init__(self, path, **kwargs):
        with open(path, encoding="utf-8") as handle:
            verdict = handle.read().strip()
        if verdict == "truncated":
            raise ValueError("no element found: line 9000, column 0")
        self.final_structure = result_cases.FakeStructure()
        self.final_energy = -4.0
        self.ionic_steps = [1, 2]
        self.converged_electronic = verdict not in ("electronic",)
        self.converged_ionic = None if verdict == "unknown" else verdict != "ionic"
        self.tdos = None
        self.efermi = 0.0
        self.parameters = {}


@contextmanager
def verdict_pymatgen():
    with result_cases.fake_pymatgen_results_modules():
        sys.modules["pymatgen.io.vasp.outputs"].Vasprun = VerdictVasprun
        yield


def _write_stage(run_dir, name, verdict=None, files=("CONTCAR", "OUTCAR")):
    directory = run_dir / name
    directory.mkdir(parents=True, exist_ok=True)
    if verdict is not None:
        (directory / "vasprun.xml").write_text(verdict, encoding="utf-8")
        for filename in files:
            (directory / filename).write_text(f"{filename}\n", encoding="utf-8")
    return directory


def _spec(run_dir, workflow, result_stage):
    root = run_dir.as_posix()
    return {
        **result_cases.submission_spec,
        "flow_spec": {"workflow_spec": workflow, "workflow": "custom_workflow", "potcar_functional": "PBE_64"},
        "paths": {
            "run_dir": root,
            "result_dir": f"{root}/{result_stage}",
            "stage_dirs": {f"stage_0{index}": f"{root}/stage_0{index}" for index in range(1, len(workflow["stages"]) + 1)},
        },
    }


def _monitoring(state="TIMEOUT", summary="FAILURE", exit_code="0:15"):
    return {**result_cases.monitoring_success, "slurm_state": state, "summary": summary, "exit_code": exit_code}


class LocalSectionRunner(result_cases.ResultsRunner):
    """Runs the remote parser here, beside real stage directories, and keeps its sections."""

    def __init__(self, *, keep_sections=None):
        super().__init__()
        self.keep_sections = keep_sections
        self.calls = 0

    def is_file(self, remote_path):
        self.checked_paths.append(remote_path)
        return os.path.isfile(remote_path)

    def run_python_sections(self, source, *, python, silence_timeout_s):
        self.calls += 1
        stream = io.StringIO()
        with verdict_pymatgen(), redirect_stdout(stream):
            exec(source, {"__name__": "__main__"})
        stdout = stream.getvalue()
        timed_out = False
        if self.keep_sections is not None:
            # The output stops after this many sections: the reader's silence limit.
            blocks = stdout.split(RESULT_SECTION_END + "\n")
            stdout = "".join(block + RESULT_SECTION_END + "\n" for block in blocks[: self.keep_sections])
            timed_out = True
        return RemoteCommandResult(
            command="remote parser",
            returncode=-1 if timed_out else 0,
            stdout=stdout,
            elapsed_s=0.5,
            metadata={"silence_timeout": timed_out},
        )


def _stages(result):
    return {stage["stage"]: stage["outcome"] for stage in result["stage_execution"]["stages"]}


def test_a_timed_out_job_returns_its_finished_stages(tmp_path):
    # Stage 1 converged, stage 2 was cut off mid-write, stage 3 never started.
    _write_stage(tmp_path, "stage_01", "converged")
    _write_stage(tmp_path, "stage_02", "truncated")
    results.clear_results_cache()
    runner = LocalSectionRunner()
    result = results.load_results_for_ended_job(
        _monitoring(), submission_spec=_spec(tmp_path, RELAXED_ENERGY, "stage_03"), runner_factory=lambda: runner,
    )

    assert result["job_state"] == "TIMEOUT" and result["job_exit_code"] == "0:15"
    assert result["status"] == "no_result"
    assert result["outcome"] == {"status": "not_finished", "reason": "vasprun.xml not written"}
    assert result["missing_files"] == ["CONTCAR", "OUTCAR", "vasprun.xml"]
    stages = _stages(result)
    assert stages[1]["status"] == "converged"
    assert stages[1]["energy_per_atom_ev"] == -2.0 and stages[1]["final_formula"] == "Si"
    assert stages[2] == {
        "status": "not_finished",
        "reason": "vasprun.xml did not parse completely: no element found: line 9000, column 0",
    }
    assert stages[3] == {"status": "not_finished", "reason": "stage directory not found"}
    assert result["stage_execution"]["schema_version"] == 2
    assert "not_parsed" not in result


def test_an_unconverged_stage_gives_the_statement_and_no_values(tmp_path):
    _write_stage(tmp_path, "stage_01", "ionic")
    _write_stage(tmp_path, "stage_02", "converged")
    _write_stage(tmp_path, "stage_03", "electronic")
    results.clear_results_cache()
    result = results.load_results_for_ended_job(
        _monitoring("COMPLETED", "SUCCESS", "0:0"),
        submission_spec=_spec(tmp_path, RELAXED_ENERGY, "stage_03"),
        runner_factory=LocalSectionRunner,
    )

    assert result["status"] == "no_result"
    assert result["outcome"]["statement"] == (
        "VASP did not converge this stage (electronic: NELM reached); no result is provided"
    )
    assert "final_energy_ev" not in result and "viewer" not in result
    stages = _stages(result)
    assert stages[1] == {
        "status": "not_converged",
        "converged_electronic": True,
        "converged_ionic": False,
        "statement": "VASP did not converge this stage (ionic: NSW reached); no result is provided",
    }
    assert stages[2]["status"] == "converged" and stages[2]["energy_per_atom_ev"] == -2.0


def test_a_converged_report_after_an_unconverged_relaxation_withholds_the_relaxation_values(tmp_path):
    _write_stage(tmp_path, "stage_01", "converged")
    _write_stage(tmp_path, "stage_02", "ionic")
    _write_stage(tmp_path, "stage_03", "converged")
    results.clear_results_cache()
    result = results.load_results_for_ended_job(
        _monitoring("COMPLETED", "SUCCESS", "0:0"),
        submission_spec=_spec(tmp_path, RELAXED_ENERGY, "stage_03"),
        runner_factory=LocalSectionRunner,
    )

    assert result["status"] == "success" and result["energy_per_atom_ev"] == -2.0
    assert result["geometry_relaxation"] == {
        "status": "not_converged",
        "statement": "VASP did not converge this stage (ionic: NSW reached); no result is provided",
    }
    assert _stages(result)[2]["status"] == "not_converged"


def test_no_readable_verdict_is_a_logged_bmd_defect(tmp_path, caplog):
    _write_stage(tmp_path, "stage_01", "unknown")
    _write_stage(tmp_path, "stage_02", "converged")
    _write_stage(tmp_path, "stage_03", "converged")
    results.clear_results_cache()
    with caplog.at_level(logging.ERROR, logger="backend.results"):
        result = results.load_results_for_ended_job(
            _monitoring("COMPLETED", "SUCCESS", "0:0"),
            submission_spec=_spec(tmp_path, RELAXED_ENERGY, "stage_03"),
            runner_factory=LocalSectionRunner,
        )

    outcome = _stages(result)[1]
    assert outcome["status"] == "not_assessed" and outcome["energy_per_atom_ev"] == -2.0
    assert outcome["convergence_assessment"] == {
        "status": "not_assessed", "defect": True, "reason": "converged_ionic not reported",
    }
    assert "Convergence not assessed (BMD defect), job 123456, stage 1: converged_ionic not reported" in caplog.text


def _write_phonon_run(run_dir, verdicts):
    _write_stage(run_dir, "stage_01", "converged")
    displacements = run_dir / "stage_02" / "run_phonon_displacements"
    for index, verdict in enumerate(verdicts, start=1):
        _write_stage(displacements, f"phonon_static_{index}_of_{len(verdicts)}", verdict, files=())
    analysis = run_dir / "stage_02" / "generate_frequencies_eigenvectors"
    analysis.mkdir(parents=True)
    for filename in ("phonon_band_structure.yaml", "phonon_dos.yaml", "phonopy.yaml"):
        (analysis / filename).write_text("not read\n", encoding="utf-8")


def test_a_displacement_vasp_did_not_converge_withholds_the_phonons(tmp_path):
    _write_phonon_run(tmp_path, ["converged", "electronic", "converged"])
    results.clear_results_cache()
    result = results.load_results_for_ended_job(
        _monitoring("COMPLETED", "SUCCESS", "0:0"),
        submission_spec=_spec(tmp_path, PHONONS, "stage_02"),
        runner_factory=LocalSectionRunner,
    )

    statement = "VASP did not converge this stage (electronic: NELM reached); no result is provided"
    phonon_stage = _stages(result)[2]
    assert phonon_stage["status"] == "not_converged" and phonon_stage["statement"] == statement
    assert phonon_stage["runs_not_converged"] == ["run_phonon_displacements/phonon_static_2_of_3"]
    assert phonon_stage["run_count"] == 3
    # The relaxation converged and keeps its values; the phonons are withheld.
    assert result["status"] == "success" and result["energy_per_atom_ev"] == -2.0
    assert result["phonons"]["available"] is False
    assert result["phonons"]["withheld"] == {"status": "not_converged", "statement": statement}
    assert not [plot for plot in result["visualizations"] if "phonon" in str(plot.get("id"))]


def test_every_displacement_converged_reads_the_phonons(tmp_path):
    _write_phonon_run(tmp_path, ["converged", "converged"])
    results.clear_results_cache()
    result = results.load_results_for_ended_job(
        _monitoring("COMPLETED", "SUCCESS", "0:0"),
        submission_spec=_spec(tmp_path, PHONONS, "stage_02"),
        runner_factory=LocalSectionRunner,
    )

    assert _stages(result)[2] == {
        "status": "converged",
        "run_count": 2,
        "runs": [
            {"run": f"run_phonon_displacements/phonon_static_{index}_of_2", "status": "converged",
             "converged_electronic": True, "converged_ionic": None, "final_energy_ev": -4.0,
             "energy_per_atom_ev": -2.0, "natoms": 2, "final_formula": "Si", "ionic_steps": 2}
            for index in (1, 2)
        ],
    }
    assert "withheld" not in result["phonons"]


def test_sections_after_the_silence_limit_are_listed_and_the_result_is_not_cached(tmp_path):
    _write_stage(tmp_path, "stage_01", "converged")
    _write_stage(tmp_path, "stage_02", "converged")
    _write_stage(tmp_path, "stage_03", "converged")
    results.clear_results_cache()
    spec = _spec(tmp_path, RELAXED_ENERGY, "stage_03")
    # The manifest and stage 1 arrive; then the output stops.
    runner = LocalSectionRunner(keep_sections=2)
    result = results.load_results_for_ended_job(_monitoring(), submission_spec=spec, runner_factory=lambda: runner)

    assert result["status"] == "no_result"
    assert result["outcome"] == {"status": "not_parsed", "reason": "no output for 900 s"}
    assert result["not_parsed"] == [
        {"section": "stage:2", "reason": "not_parsed: no output for 900 s"},
        {"section": "stage:3", "reason": "not_parsed: no output for 900 s"},
        {"section": "reported", "reason": "not_parsed: no output for 900 s"},
    ]
    assert _stages(result)[1]["status"] == "converged"
    assert results.results_cache_info()["size"] == 0

    complete = LocalSectionRunner()
    again = results.load_results_for_ended_job(_monitoring(), submission_spec=spec, runner_factory=lambda: complete)
    assert complete.calls == 1 and again["status"] == "success" and "not_parsed" not in again
    assert results.results_cache_info()["size"] == 1


def test_the_cache_is_keyed_on_the_job_state(tmp_path):
    for name in ("stage_01", "stage_02", "stage_03"):
        _write_stage(tmp_path, name, "converged")
    results.clear_results_cache()
    spec = _spec(tmp_path, RELAXED_ENERGY, "stage_03")
    first = LocalSectionRunner()
    results.load_results_for_ended_job(_monitoring("TIMEOUT"), submission_spec=spec, runner_factory=lambda: first)
    second = LocalSectionRunner()
    results.load_results_for_ended_job(_monitoring("CANCELLED"), submission_spec=spec, runner_factory=lambda: second)
    third = LocalSectionRunner()
    cached = results.load_results_for_ended_job(_monitoring("TIMEOUT"), submission_spec=spec, runner_factory=lambda: third)
    assert (first.calls, second.calls, third.calls) == (1, 1, 0)
    assert cached["job_state"] == "TIMEOUT"
    assert all(key.endswith(("|TIMEOUT", "|CANCELLED")) for key in results.results_cache_info()["keys"])
    results.clear_results_cache()


def test_no_section_at_all_is_a_parsing_failure():
    class SilentRunner(result_cases.RemoteParserRunner):
        def run_python_sections(self, source, *, python, silence_timeout_s):
            return RemoteCommandResult(command="p", returncode=-1, metadata={"silence_timeout": True})

    results.clear_results_cache()
    result = results.load_results_for_ended_job(
        result_cases.monitoring_success, submission_spec=result_cases.submission_spec, runner_factory=SilentRunner,
    )
    assert result["status"] == "failed" and result["stage"] == "Results Parsing"
    assert result["reason"] == "Remote parser gave no output for 900 s."


def test_the_default_runner_keeps_nothing_when_its_time_limit_is_reached():
    class Runner:
        def run_python(self, source, *, python, check=False, timeout_s=None):
            assert timeout_s == 12
            raise TimeoutError("timed out")

    command = RemoteRunner.run_python_sections(Runner(), "print(1)", python="python3", silence_timeout_s=12)
    assert command.stdout == "" and command.metadata == {"silence_timeout": True}


class FakeChannel:
    """A paramiko channel that sends some output, then goes silent or exits."""

    def __init__(self, chunks, *, exits):
        self.chunks = list(chunks)
        self.exits = exits
        self.closed = False

    def recv_ready(self):
        return bool(self.chunks)

    def recv(self, size):
        return self.chunks.pop(0)

    def recv_stderr_ready(self):
        return False

    def recv_stderr(self, size):
        return b""

    def exit_status_ready(self):
        return self.exits and not self.chunks

    def recv_exit_status(self):
        return 0

    def close(self):
        self.closed = True


def _paramiko_runner(channel, monkeypatch):
    from backend import paramiko_remote

    stdout = types.SimpleNamespace(channel=channel, close=lambda: None)
    client = types.SimpleNamespace(
        exec_command=lambda command, get_pty, timeout: (types.SimpleNamespace(close=lambda: None), stdout,
                                                        types.SimpleNamespace(close=lambda: None)),
    )
    runner = paramiko_remote.ParamikoRemoteRunner.__new__(paramiko_remote.ParamikoRemoteRunner)
    runner.client = client
    runner._ssh_exec_count = 0
    monkeypatch.setattr(runner, "ensure_available", lambda: None, raising=False)
    monkeypatch.setattr(paramiko_remote, "SECTION_POLL_INTERVAL_S", 0.001)
    return runner


def test_the_paramiko_reader_keeps_the_sections_received_before_a_silence(monkeypatch):
    section = f"{RESULT_SECTION_START} stage:1\n{{}}\n{RESULT_SECTION_END}\n".encode()
    channel = FakeChannel([section], exits=False)
    runner = _paramiko_runner(channel, monkeypatch)
    command = runner.run_python_sections("print(1)", python="python3", silence_timeout_s=0.05)
    assert command.metadata == {"silence_timeout": True}
    assert command.stdout == section.decode()
    assert results.remote_result_sections(command.stdout) == [("stage:1", {})]
    assert channel.closed is True


def test_the_paramiko_reader_returns_everything_when_the_parser_exits(monkeypatch):
    chunks = [b"a" * 10, b"b" * 10]
    runner = _paramiko_runner(FakeChannel(chunks, exits=True), monkeypatch)
    command = runner.run_python_sections("print(1)", python="python3", silence_timeout_s=5)
    assert command.metadata == {"silence_timeout": False}
    assert command.returncode == 0 and command.stdout == "a" * 10 + "b" * 10


def test_an_incomplete_last_section_is_left_out():
    text = (
        f"{RESULT_SECTION_START} manifest\n{json.dumps({'sections': ['stage:1', 'reported']})}\n{RESULT_SECTION_END}\n"
        f"{RESULT_SECTION_START} stage:1\n{{\"stage\": 1"
    )
    assert [name for name, _ in results.remote_result_sections(text)] == ["manifest"]


def _render(summary):
    from tests.test_geometry_convergence_records import _render_results

    return _render_results(summary)


def test_the_page_frames_an_ended_job_and_states_an_unconverged_report():
    html = _render({
        "status": "no_result",
        "job_state": "TIMEOUT",
        "job_exit_code": "0:15",
        "outcome": {"status": "not_converged",
                    "statement": "VASP did not converge this stage (ionic: NSW reached); no result is provided"},
        "missing_files": ["DOSCAR"],
        "not_parsed": [{"section": "stage:3", "reason": "not_parsed: no output for 900 s"}],
        "stage_execution": {"schema_version": 2, "correction_count": 0, "stages_with_corrections": [], "stages": [
            {"stage": 1, "stage_type": "relax", "status": "available", "incar": {"status": "available", "values": {}},
             "custodian": {"status": "available", "correction_count": 0, "corrections": []},
             "outcome": {"status": "converged", "energy_per_atom_ev": -5.4}},
            {"stage": 2, "stage_type": "relax", "status": "available", "incar": {"status": "available", "values": {}},
             "custodian": {"status": "available", "correction_count": 0, "corrections": []},
             "outcome": {"status": "not_assessed", "energy_per_atom_ev": -5.41,
                         "convergence_assessment": {"status": "not_assessed", "defect": True,
                                                    "reason": "converged_ionic not reported"}}},
        ]},
    })
    assert 'data-results-no-result' in html and 'data-results-outcome="not_converged"' in html
    assert "The job ended TIMEOUT (exit code 0:15); these are the results of its finished stages" in html
    assert "VASP did not converge this stage (ionic: NSW reached); no result is provided" in html
    assert "Not written by the reported stage: DOSCAR." in html
    assert 'data-stage-outcome="converged">Converged; -5.4 eV/atom' in html
    assert "-5.41 eV/atom. Convergence not assessed (BMD defect): converged_ionic not reported" in html
    assert 'data-stage-execution-not-parsed="stage:3"' in html
    assert "Results Summary Failed" not in html
    # The panel opens when a stage did not converge.
    assert 'data-stage-execution-corrections="0" open' in html


def test_the_page_marks_a_report_whose_convergence_was_not_assessed():
    html = _render({
        "job_state": "COMPLETED", "job_exit_code": "0:0",
        "convergence_assessment": {"status": "not_assessed", "defect": True, "reason": "converged_ionic not reported"},
    })
    assert "Convergence not assessed (BMD defect): converged_ionic not reported" in html
    assert 'data-results-job-state="COMPLETED"' in html


@pytest.fixture(autouse=True)
def _clear_cache():
    results.clear_results_cache()
    yield
    results.clear_results_cache()


# ------------------------------------------------- contained reads under a silence limit (R21)


def test_a_contained_read_longer_than_the_old_60_s_limit_is_returned_whole(monkeypatch):
    """R21 (28 Dec 2026): a silence limit, not 60 s for the whole read (up to v1.11.0, feb3628)."""

    import base64

    from backend import paramiko_remote

    data = bytes(range(256)) * 1024
    lines = [f"D {base64.b64encode(data[i:i + 65536]).decode()}\n".encode() for i in range(0, len(data), 65536)]
    channel = FakeChannel(lines + [b'{"ok": true}\n'], exits=True)
    runner = _paramiko_runner(channel, monkeypatch)
    clock = {"now": 0.0}

    def recv(size):
        clock["now"] += 50.0  # each chunk arrives 50 s after the last: 250 s in all
        return channel.chunks.pop(0)

    channel.recv = recv
    import time as real_time

    monkeypatch.setattr(paramiko_remote, "time", types.SimpleNamespace(
        monotonic=lambda: clock["now"], time=real_time.time, sleep=real_time.sleep,
        perf_counter=real_time.perf_counter, strftime=real_time.strftime))
    assert runner.read_contained_file("/run", ["OUTCAR"], max_bytes=None) == data
    assert clock["now"] > 60


def test_a_contained_read_that_goes_silent_is_refused(monkeypatch):
    from backend.secure_remote_read import ContainedReadError

    from backend import paramiko_remote

    monkeypatch.setattr(paramiko_remote, "CONTAINED_READ_SILENCE_S", 0.05)
    runner = _paramiko_runner(FakeChannel([b"D AAAA\n"], exits=False), monkeypatch)
    with pytest.raises(ContainedReadError) as excinfo:
        runner.read_contained_file("/run", ["OUTCAR"], max_bytes=None)
    assert excinfo.value.code == "silence_timeout"


def test_the_contained_read_prints_the_file_in_chunks_as_it_reads_it(tmp_path):
    import subprocess
    import sys

    from backend.secure_remote_read import parse_remote_output, remote_source

    if not hasattr(os, "O_NOFOLLOW"):
        pytest.skip("the contained read needs the Linux open flags")
    (tmp_path / "OUTCAR").write_bytes(b"x" * (3 * 65536 + 5))
    done = subprocess.run([sys.executable, "-I", "-"], input=remote_source(str(tmp_path), ["OUTCAR"], None),
                          capture_output=True, text=True, timeout=60)
    assert sum(line.startswith("D ") for line in done.stdout.splitlines()) == 4
    assert parse_remote_output(done.stdout, None) == b"x" * (3 * 65536 + 5)
    # Without the final status line the read did not finish: nothing is returned.
    with pytest.raises(Exception):
        parse_remote_output(done.stdout.rsplit("{", 1)[0], None)
