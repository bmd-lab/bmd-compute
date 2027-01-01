"""Readers of v1.11.0-and-earlier geometry-convergence records.

BMD Adaptive Geometry Relaxation v1 (``bmd_compute.geometry_convergence/1``)
ran in v1.11.0 (feb3628) and earlier and was removed in v2.0.0 (VASP's own
convergence decides). Runs made with it keep their stored record and accepted
geometry; these tests keep the results, monitoring and display readers of
those runs working. The stored workflows and records here are written as
v1.11.0 wrote them (``_v111_spec``, ``V111_POLICY``), since v2.0.0 plans no
longer carry the record. Moved from ``test_geometry_convergence.py``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import main
import test_geometry_relaxation_protocol as protocol_cases
from backend.calculations import geometry_convergence as gc
from backend.results import results_location_from_submission_spec

_plan = protocol_cases._plan

# What v1.11.0 froze on the final relaxation pass (and on the phonon force
# stage it fed) for an initial cutoff of 350 eV.
V111_POLICY = {
    "rule": {"id": "bmd_compute.geometry_convergence", "version": 1},
    "initial_encut": 350,
    "refinement_encut": 500,
    "probe_encut": 700,
    "max_refinements": 1,
    "acceptance": {
        "max_force_ev_a": 0.001,
        "max_abs_pressure_kbar": 1.0,
        "max_abs_stress_component_kbar": 2.0,
        "max_magnetisation_change_mub": 0.1,
    },
}
RECORD_SCHEMA = "bmd_compute.geometry_convergence_record"
RECORD_SCHEMA_VERSION = 1
STATUS_UNRESOLVED = "unresolved"
STATUS_INVALID_EVIDENCE = "invalid_evidence"
STATUS_EXECUTION_FAILURE = "execution_failure"
STATUS_RESOURCE_BUDGET = "resource_budget_exhausted"
STATUS_IN_PROGRESS = "in_progress"
OUTCOME_UNRESOLVED = "unresolved_after_refinement"
OUTCOME_ACCEPTED_WITHOUT_REFINEMENT = "accepted_without_refinement"
OUTCOME_ACCEPTED_AFTER_REFINEMENT = "accepted_after_refinement"


# The Custom PBE DOS chain: the PBE two-pass relaxation followed by other
# stages, as the Electronic DOS had until r2SCAN spec PR 7 moved it to the
# r2SCAN geometry (v1.11.0: relaxed_energy).
PBE_DOS = "custom_pbe_dos"


def _source_plan(desired_output):
    if desired_output == PBE_DOS:
        return _plan(custom=protocol_cases._base_dos_chain())
    return _plan(desired_output=desired_output)


def _v111_workflow(desired_output):
    """A v2.0.0 plan's workflow with the record v1.11.0 froze onto it."""

    workflow = copy.deepcopy(_source_plan(desired_output).workflow_spec.to_dict())
    stages = workflow["stages"]
    for index, stage in enumerate(stages):
        # v1.11.0 ran these stages in PBE; a v3.0.0 plan builds them in PBEsol
        # (r2SCAN spec section 13), so the stored theory is written back.
        if stage["theory"] == "pbesol":
            stage["theory"] = "pbe"
        options = stage.setdefault("options", {})
        final_pass = stage["stage_type"] == "relax" and (options.get("geometry_relaxation") or {}).get("pass") == 2
        feeds = (
            stage["stage_type"] == "phonon_forces"
            and index > 0
            and ((stages[index - 1].get("options") or {}).get("geometry_relaxation") or {}).get("pass") == 2
        )
        if final_pass or feeds:
            options[gc.OPTION_KEY] = copy.deepcopy(V111_POLICY)
    return workflow


def _v111_spec(desired_output):
    spec = copy.deepcopy(dict(_source_plan(desired_output).submission_spec))
    spec["flow_spec"] = {**spec["flow_spec"], "workflow_spec": _v111_workflow(desired_output)}
    return spec


def test_results_report_the_accepted_geometry_and_the_record():
    spec = _v111_spec("phonons")
    spec["paths"] = {**spec["paths"], "run_dir": "/runs/x"}
    location = results_location_from_submission_spec(spec)
    assert location["output_dir"] == "/runs/x/geometry_convergence/accepted"
    assert location["optional_result_file_paths"]["geometry_convergence_record"] == "/runs/x/geometry_convergence/geometry_convergence.json"
    # BMD standard 3: a PBE two-pass relaxation followed by other stages (the
    # Custom PBE DOS chain; the Electronic DOS until spec PR 7), read from its
    # DOS stage (v1.11.0: relaxed_energy, stage_03).
    energy = _v111_spec(PBE_DOS)
    energy["paths"] = {**energy["paths"], "run_dir": "/runs/y"}
    location = results_location_from_submission_spec(energy)
    assert location["output_dir"].endswith("/stage_04")
    assert location["optional_result_file_paths"]["geometry_relaxation_vasprun"] == "/runs/y/geometry_convergence/accepted/vasprun.xml"


def test_remote_parser_summarises_the_record(tmp_path):
    from backend.remote_result_parser import geometry_convergence_payload

    path = tmp_path / "geometry_convergence.json"
    path.write_text(json.dumps({"schema": RECORD_SCHEMA, "schema_version": 1, "status": "in_progress", "pending_stage": {"operation": "refinement"}}))
    summary = geometry_convergence_payload(str(path))
    assert (summary["status"], summary["category"], summary["outcome"], summary["pending_operation"]) == (
        "interrupted", "interrupted_or_abandoned", "interrupted", "refinement"
    )
    assert any("stopped during refinement without an observed failure" in reason for reason in summary["reasons"])
    path.write_text("{")
    assert geometry_convergence_payload(str(path))["status"] == "unavailable"
    assert geometry_convergence_payload(None) is None


def _adaptive_job_record(run_dir=None):
    import test_monitor_trust_boundary as boundary

    spec = boundary.submission_spec()
    # BMD standard 3: the PBE two-pass relaxation (v1.11.0: relaxed_structure).
    spec["flow_spec"]["workflow_spec"] = _v111_workflow(PBE_DOS)
    spec["flow_spec"]["workflow"] = "custom_workflow"
    if run_dir is not None:
        spec["paths"]["run_dir"] = str(run_dir)
    run_dir = spec["paths"]["run_dir"]
    # One directory per stage of the four-stage Electronic DOS workflow
    # (v1.11.0: the two relaxations of relaxed_structure).
    spec["paths"]["stage_dirs"] = {
        name: f"{run_dir}/{name}" for name in ("relax_01", "relax_02", "stage_03", "stage_04")
    }
    return boundary, spec, boundary.job_record(spec=spec)


def _write_record(run_dir, record):
    directory = Path(run_dir) / gc.STAGE_DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / gc.RECORD_FILENAME
    path.write_text(record if isinstance(record, str) else json.dumps(record), encoding="utf-8")
    return path


class _DiagnosticRunner:
    """The monitoring boundary: job record over the general reader; the
    convergence record only through the contained-read helper (real checks,
    on a local run directory)."""

    def __init__(self, job_record, state="FAILED"):
        self.job_record, self.state = job_record, state
        self.general_reads = []
        self.contained_reads = []
        self.query_calls = []

    def connect(self, profile):
        pass

    def close(self):
        pass

    def is_file(self, path):
        self.general_reads.append(path)
        return "geometry_convergence" not in path

    def read_text(self, path, *, max_bytes=None):
        self.general_reads.append(path)
        assert "geometry_convergence" not in path, "the record must not be read through the general reader"
        return json.dumps(self.job_record)

    def read_contained_file(self, root, parts, *, max_bytes, python=None):
        from backend.secure_remote_read import read_contained_regular_file

        self.contained_reads.append((root, tuple(parts), max_bytes))
        return read_contained_regular_file(root, parts, max_bytes)

    def query_job(self, job_id):
        from backend.remote import RemoteJobStatus

        self.query_calls.append(job_id)
        return RemoteJobStatus(job_id=job_id, state=self.state, exit_code="1:0" if self.state == "FAILED" else "0:0",
                               raw={"brief": f"{job_id}|{self.state}"})


def _monitor(job_record, *, attempt=None, state="FAILED"):
    from backend.monitoring import monitor_submitted_job

    import test_monitor_trust_boundary as boundary

    runner = _DiagnosticRunner(job_record, state=state)
    result, record = monitor_submitted_job(
        boundary.JOB_ID, authenticated_attempt_id=attempt or boundary.ATTEMPT_ID, runner_factory=lambda: runner
    )
    return result, record, runner


def _unresolved_record():
    return {
        "schema": RECORD_SCHEMA,
        "schema_version": RECORD_SCHEMA_VERSION,
        "status": STATUS_UNRESOLVED,
        "outcome": OUTCOME_UNRESOLVED,
        "reasons": ["probe |hydrostatic pressure| (kbar) 4 exceeds 1", "the permitted refinement is exhausted"],
        "policy": {**V111_POLICY, "injected": "<script>"},
        "refinements": 1,
        "attempts": [
            {"role": "initial", "relaxation_stage": "final pass (stage 2 of the canonical relaxation)", "relaxation_encut": 350,
             "probe_encut": 700, "relaxation_dir": "/secret/run/relax_02", "probe": {"max_force_ev_a": 0.0, "pressure_kbar": 4.0, "max_stress_kbar": 6.0},
             "category": "rejected", "decision": "refine", "checks": [], "reasons": ["probe |hydrostatic pressure| (kbar) 4 exceeds 1"]},
            {"role": "refinement", "relaxation_stage": "refinement relaxation", "relaxation_encut": 500, "probe_encut": 700,
             "probe": {"max_force_ev_a": 0.0, "pressure_kbar": 3.0, "max_stress_kbar": 5.0},
             "category": "rejected", "decision": "stop", "checks": [], "reasons": ["probe |hydrostatic pressure| (kbar) 3 exceeds 1"]},
        ],
    }


def test_an_authorized_failed_adaptive_job_shows_its_bounded_convergence_record(tmp_path):
    boundary, spec, job_record = _adaptive_job_record(tmp_path / "run")
    _write_record(tmp_path / "run", _unresolved_record())
    result, record, runner = _monitor(job_record)
    assert result["summary"] == "FAILURE"  # still a failed calculation
    convergence = result["geometry_convergence"]
    assert (convergence["status"], convergence["category"]) == ("unresolved", "scientific_non_acceptance")
    assert [a["relaxation_encut"] for a in convergence["attempts"]] == [350, 500]
    assert convergence["attempts"][1]["probe_pressure_kbar"] == 3.0
    shown = json.dumps(convergence)
    assert "/secret/run" not in shown and "injected" not in shown  # no paths, no unapproved fields
    # Exactly one fixed file under the authenticated run directory, through the contained reader.
    assert runner.contained_reads == [(str(tmp_path / "run"), (gc.STAGE_DIRECTORY, gc.RECORD_FILENAME), 1024 * 1024)]
    assert not [p for p in runner.general_reads if "geometry_convergence" in p]
    # The page shows it, still as a failure.
    response = boundary.refresh_with_factory(lambda: _DiagnosticRunner(job_record), main.monitor_state_json(submission_spec=spec))
    html = boundary.response_html(response)
    assert 'data-geometry-convergence="scientific_non_acceptance"' in html
    assert "Not accepted (scientific criteria)" in html and "the permitted refinement is exhausted" in html
    assert 'class="pill failed">FAILURE<' in html


@pytest.mark.parametrize(
    ("status", "category"),
    [
        (STATUS_INVALID_EVIDENCE, "missing_or_invalid_evidence"),
        (STATUS_EXECUTION_FAILURE, "execution_failure"),
        (STATUS_RESOURCE_BUDGET, "resource_exhaustion"),
        (STATUS_IN_PROGRESS, "interrupted_or_abandoned"),
    ],
)
def test_diagnostic_categories_are_distinguished(tmp_path, status, category):
    boundary, spec, job_record = _adaptive_job_record(tmp_path / "run")
    _write_record(tmp_path / "run", {**_unresolved_record(), "status": status, "outcome": None if status == STATUS_IN_PROGRESS else status,
                                     "pending_stage": {"operation": "probe_final"}})
    result, _, _ = _monitor(job_record)
    assert result["geometry_convergence"]["category"] == category


def test_an_unauthorized_request_never_reads_the_convergence_record(tmp_path):
    import test_monitor_trust_boundary as boundary

    boundary_, spec, job_record = _adaptive_job_record(tmp_path / "run")
    _write_record(tmp_path / "run", _unresolved_record())
    result, record, runner = _monitor(job_record, attempt=boundary.OTHER_ATTEMPT_ID)
    assert result["status"] == "failed" and record is None and "geometry_convergence" not in result
    assert runner.contained_reads == [] and runner.query_calls == []


def test_no_diagnostic_for_successful_or_non_adaptive_jobs(tmp_path):
    import test_monitor_trust_boundary as boundary

    _, spec, job_record = _adaptive_job_record(tmp_path / "run")
    _write_record(tmp_path / "run", _unresolved_record())
    result, _, runner = _monitor(job_record, state="COMPLETED")
    assert result["summary"] == "SUCCESS" and "geometry_convergence" not in result and runner.contained_reads == []
    result, _, runner = _monitor(boundary.job_record())
    assert result["summary"] == "FAILURE" and "geometry_convergence" not in result and runner.contained_reads == []


def test_a_missing_record_is_reported_without_failing_monitoring(tmp_path):
    _, spec, job_record = _adaptive_job_record(tmp_path / "run")
    (tmp_path / "run").mkdir()
    result, _, _ = _monitor(job_record)
    assert result["status"] == "success" and result["geometry_convergence"]["status"] == "unavailable"


def _replace_with_symlink(run_dir, target):
    path = Path(run_dir) / gc.STAGE_DIRECTORY / gc.RECORD_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        path.unlink()
    path.symlink_to(target)


@pytest.mark.parametrize("where", ["outside", "inside"])
def test_a_symlinked_record_gives_no_diagnostic(tmp_path, where):
    run = tmp_path / "run"
    _, spec, job_record = _adaptive_job_record(run)
    target = (tmp_path / "elsewhere.json") if where == "outside" else (run / "copy.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(_unresolved_record()))
    _replace_with_symlink(run, target)
    result, _, runner = _monitor(job_record)
    assert result["summary"] == "FAILURE" and "geometry_convergence" not in result
    assert len(runner.contained_reads) == 1


def test_a_symlinked_record_directory_gives_no_diagnostic(tmp_path):
    run = tmp_path / "run"
    _, spec, job_record = _adaptive_job_record(run)
    _write_record(tmp_path / "other", _unresolved_record())
    run.mkdir()
    (run / gc.STAGE_DIRECTORY).symlink_to(tmp_path / "other" / gc.STAGE_DIRECTORY)
    result, _, _ = _monitor(job_record)
    assert "geometry_convergence" not in result


@pytest.mark.parametrize(
    "content",
    [
        "x" * (1024 * 1024 + 1),
        json.dumps({"schema": RECORD_SCHEMA, "schema_version": 1, "status": "unresolved"}) + " " * (1024 * 1024),
    ],
    ids=["oversized", "valid-json-then-padding"],
)
def test_an_oversized_record_gives_no_diagnostic(tmp_path, content):
    _, spec, job_record = _adaptive_job_record(tmp_path / "run")
    _write_record(tmp_path / "run", content)
    result, _, _ = _monitor(job_record)
    assert "geometry_convergence" not in result


@pytest.mark.parametrize("kind", ["fifo", "directory"])
def test_a_non_regular_record_gives_no_diagnostic(tmp_path, kind):
    import os

    run = tmp_path / "run"
    _, spec, job_record = _adaptive_job_record(run)
    path = run / gc.STAGE_DIRECTORY / gc.RECORD_FILENAME
    path.parent.mkdir(parents=True)
    os.mkfifo(path) if kind == "fifo" else path.mkdir()
    result, _, _ = _monitor(job_record)
    assert "geometry_convergence" not in result


@pytest.mark.parametrize(
    "content",
    ["{", json.dumps(["not", "a", "record"]), json.dumps({"schema": "other", "status": "unresolved"}),
     json.dumps({"schema": RECORD_SCHEMA, "schema_version": 1, "status": "made_up"}), b"\xff\xfe".decode("latin-1")],
)
def test_a_malformed_record_gives_no_diagnostic(tmp_path, content):
    _, spec, job_record = _adaptive_job_record(tmp_path / "run")
    _write_record(tmp_path / "run", content)
    result, _, _ = _monitor(job_record)
    assert "geometry_convergence" not in result


def test_contained_read_returns_the_checked_file_even_if_the_path_is_replaced(tmp_path):
    from backend.secure_remote_read import read_contained_regular_file

    path = _write_record(tmp_path / "run", "original")

    def replace(checked_path):
        assert checked_path == str(path)
        path.unlink()
        path.write_text("substituted")  # a new file at the same path after the checks

    data = read_contained_regular_file(str(tmp_path / "run"), (gc.STAGE_DIRECTORY, gc.RECORD_FILENAME), 1024, _after_open=replace)
    assert data == b"original"
    os_path = tmp_path / "run" / gc.STAGE_DIRECTORY / gc.RECORD_FILENAME
    _replace_with_symlink(tmp_path / "run", tmp_path / "target")
    (tmp_path / "target").write_text("x")
    from backend.secure_remote_read import ContainedReadError

    with pytest.raises(ContainedReadError) as excinfo:
        read_contained_regular_file(str(tmp_path / "run"), (gc.STAGE_DIRECTORY, gc.RECORD_FILENAME), 1024)
    assert excinfo.value.code == "not_regular" and os_path.is_symlink()


def test_contained_read_rejects_a_grown_file_rather_than_truncating(tmp_path):
    from backend.secure_remote_read import ContainedReadError, read_contained_regular_file

    path = _write_record(tmp_path / "run", "ok")

    def grow(checked_path):
        with open(checked_path, "a") as handle:  # same inode, appended after the size check
            handle.write("x" * 2048)

    with pytest.raises(ContainedReadError) as excinfo:
        read_contained_regular_file(str(tmp_path / "run"), (gc.STAGE_DIRECTORY, gc.RECORD_FILENAME), 1024, _after_open=grow)
    assert excinfo.value.code == "too_large" and path.exists()


@pytest.mark.parametrize(
    ("root", "parts", "code"),
    [
        ("relative/run", ("geometry_convergence", "geometry_convergence.json"), "invalid_root"),
        ("/tmp", ("..", "etc"), "invalid_path"),
        ("/tmp", ("a/b",), "invalid_path"),
        ("/tmp", (), "invalid_path"),
    ],
)
def test_contained_read_refuses_unsafe_paths(root, parts, code):
    from backend.secure_remote_read import ContainedReadError, read_contained_regular_file

    with pytest.raises(ContainedReadError) as excinfo:
        read_contained_regular_file(root, parts, 1024)
    assert excinfo.value.code == code


def test_a_symlinked_run_directory_is_refused(tmp_path):
    from backend.secure_remote_read import ContainedReadError, read_contained_regular_file

    _write_record(tmp_path / "real", "{}")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    with pytest.raises(ContainedReadError) as excinfo:
        read_contained_regular_file(str(tmp_path / "link"), (gc.STAGE_DIRECTORY, gc.RECORD_FILENAME), 1024)
    assert excinfo.value.code == "root_unavailable"


def test_the_paramiko_helper_runs_the_same_checks_remotely_in_one_process(tmp_path, monkeypatch):
    # The remote command is the module's own source, executed here with this
    # Python instead of over SSH; the general readers are never used.
    import subprocess
    import sys

    from backend.paramiko_remote import ParamikoRemoteRunner
    from backend.remote import RemoteCommandResult
    from backend.secure_remote_read import ContainedReadError

    commands = []

    from backend.paramiko_remote import CONTAINED_READ_SILENCE_S

    def run_python_sections(self, source, *, python, silence_timeout_s):
        # A silence limit, not a limit on the whole read (R21).
        assert silence_timeout_s == CONTAINED_READ_SILENCE_S
        commands.append(python)
        done = subprocess.run([sys.executable, "-I", "-"], input=source, capture_output=True, text=True, timeout=60)
        return RemoteCommandResult(command="python -", returncode=done.returncode, stdout=done.stdout, stderr=done.stderr)

    monkeypatch.setattr(ParamikoRemoteRunner, "run_python_sections", run_python_sections)
    monkeypatch.setattr(ParamikoRemoteRunner, "read_bytes", lambda *a, **k: pytest.fail("general reader used"))
    runner = ParamikoRemoteRunner.__new__(ParamikoRemoteRunner)
    _write_record(tmp_path / "run", json.dumps(_unresolved_record()))
    parts = (gc.STAGE_DIRECTORY, gc.RECORD_FILENAME)
    assert json.loads(runner.read_contained_file(str(tmp_path / "run"), parts, max_bytes=1024 * 1024))["status"] == "unresolved"
    _replace_with_symlink(tmp_path / "run", tmp_path / "outside.json")
    (tmp_path / "outside.json").write_text("{}")
    with pytest.raises(ContainedReadError) as excinfo:
        runner.read_contained_file(str(tmp_path / "run"), parts, max_bytes=1024 * 1024)
    assert excinfo.value.code == "not_regular"
    from backend.config import DEFAULT_REMOTE_PYTHON

    assert commands == [DEFAULT_REMOTE_PYTHON, DEFAULT_REMOTE_PYTHON]


def test_runners_without_the_contained_reader_give_no_diagnostic(tmp_path):
    from backend.monitoring import geometry_convergence_diagnostic
    from backend.remote import RemoteRunner

    _, spec, job_record = _adaptive_job_record(tmp_path / "run")
    _write_record(tmp_path / "run", _unresolved_record())

    class Plain:
        read_contained_file = RemoteRunner.read_contained_file

    assert geometry_convergence_diagnostic(Plain(), job_record, {"summary": "FAILURE"}) is None


# ------------------------------- runner-observed failures and interruptions


def _accepted_record(stage):
    record = _unresolved_record()
    record.update(status="accepted", outcome=OUTCOME_ACCEPTED_AFTER_REFINEMENT if stage == "refinement" else OUTCOME_ACCEPTED_WITHOUT_REFINEMENT,
                  accepted_stage=stage, accepted_encut=500 if stage == "refinement" else 350, reasons=[])
    return record


def test_the_accepted_refinement_is_labelled_as_the_refinement_not_stage_2():
    from backend import remote_result_parser as parser

    refined = parser.geometry_convergence_summary(_accepted_record("refinement"))
    assert refined["accepted_stage"] == "refinement" and "refinement" in refined["accepted_stage_label"]
    assert "stage 2" not in refined["accepted_stage_label"]
    initial = parser.geometry_convergence_summary(_accepted_record("initial"))
    assert initial["accepted_stage_label"].startswith("stage 2")
    # The stress diagnostic of the result describes the accepted relaxation.
    # BMD standard 3: the PBE two-pass relaxation is Electronic DOS's, whose
    # accepted relaxation is read from its own vasprun.xml (v1.11.0:
    # relaxed_structure, whose result vasprun was the relaxation's).
    workflow = _v111_workflow(PBE_DOS)
    vasprun = protocol_cases._relax_vasprun([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
    accepted = {protocol_cases.GEOMETRY_RELAXATION_VASPRUN_KEY: "accepted/vasprun.xml"}
    relaxation = parser._geometry_relaxation_payload(
        workflow, vasprun=None, local_paths=accepted,
        vasprun_class=lambda *args, **kwargs: vasprun,
    )
    assert relaxation["stage_index"] == 2
    parser.apply_accepted_relaxation(relaxation, refined)
    assert (relaxation["stage_index"], relaxation["accepted_stage"], relaxation["stage_label"]) == (
        None, "refinement", refined["accepted_stage_label"]
    )
    kept = parser._geometry_relaxation_payload(
        workflow, vasprun=None, local_paths=accepted,
        vasprun_class=lambda *args, **kwargs: vasprun,
    )
    parser.apply_accepted_relaxation(kept, initial)
    assert kept["stage_index"] == 2 and kept["stage_label"].startswith("stage 2")
    # The results page uses the label, not "stage 2", for the refinement.
    html = _render_results({"geometry_relaxation": relaxation, "geometry_convergence": refined})
    assert "the accepted relaxation: refinement relaxation" in html
    assert "final Geometry Optimisation stage (stage None)" not in html
    assert 'data-geometry-convergence="accepted"' in html


def _render_results(extra):
    summary = {
        "status": "success", "title": "Results Summary", "final_energy_ev": -10.0, "energy_per_atom_ev": -5.0,
        "ionic_steps": 3, "electronic_convergence": True, "ionic_convergence": True, "final_formula": "Si", "natoms": 2,
        "files": {}, "diagnostics": {}, "visualizations": [], "viewer": {"format": "cif", "source": "CONTCAR", "cif": ""},
        **extra,
    }
    page = main.templates.get_template("index.html")
    from starlette.requests import Request

    request = Request({"type": "http", "method": "POST", "path": "/resume", "headers": []})
    return page.render(request=request, **main.page_context(results_summary=summary, show_submitted_workflow=True))


def test_historical_results_keep_their_stage_numbering():
    from backend import remote_result_parser as parser

    historical = {"stages": [{"stage_type": "relax", "options": {"plane_wave_cutoff": {"ENCUT": 550}}}]}
    vasprun = protocol_cases._relax_vasprun([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
    payload = parser._geometry_relaxation_payload(historical, vasprun=vasprun, local_paths={}, vasprun_class=None)
    assert payload["stage_index"] == 1 and "stage_label" not in payload


def _record_under(base):
    run = base / "a" / "b" / "run"
    _write_record(run, json.dumps(_unresolved_record()))
    return run


@pytest.mark.parametrize("level", ["top", "intermediate", "run_itself"])
def test_a_symlink_in_any_ancestor_of_the_run_directory_is_refused(tmp_path, level):
    from backend.secure_remote_read import ContainedReadError, read_contained_regular_file

    run = _record_under(tmp_path)
    parts = (gc.STAGE_DIRECTORY, gc.RECORD_FILENAME)
    assert read_contained_regular_file(str(run), parts, 1024 * 1024)  # the real path is readable
    if level == "top":
        (tmp_path / "link").symlink_to(tmp_path / "a")
        root = tmp_path / "link" / "b" / "run"
    elif level == "intermediate":
        (tmp_path / "a" / "blink").symlink_to(tmp_path / "a" / "b")
        root = tmp_path / "a" / "blink" / "run"
    else:
        (tmp_path / "a" / "b" / "runlink").symlink_to(run)
        root = tmp_path / "a" / "b" / "runlink"
    assert (root / gc.STAGE_DIRECTORY / gc.RECORD_FILENAME).read_text()  # an ordinary open follows it
    with pytest.raises(ContainedReadError) as excinfo:
        read_contained_regular_file(str(root), parts, 1024 * 1024)
    assert excinfo.value.code == "root_unavailable"


def test_a_job_whose_run_directory_has_a_symlinked_ancestor_gets_no_diagnostic(tmp_path):
    run = _record_under(tmp_path)
    (tmp_path / "a" / "blink").symlink_to(tmp_path / "a" / "b")
    _, spec, job_record = _adaptive_job_record(tmp_path / "a" / "blink" / "run")
    result, _, runner = _monitor(job_record)
    assert result["summary"] == "FAILURE" and "geometry_convergence" not in result
    assert len(runner.contained_reads) == 1
    _, spec, job_record = _adaptive_job_record(run)
    assert _monitor(job_record)[0]["geometry_convergence"]["status"] == "unresolved"


@pytest.mark.parametrize("root", ["/tmp//run", "/tmp/run/", "/tmp/./run", "/tmp/../tmp/run", "/tmp/r un", "/tmp/r\x00n"])
def test_unsafe_root_components_are_refused(root):
    from backend.secure_remote_read import ContainedReadError, read_contained_regular_file

    with pytest.raises(ContainedReadError) as excinfo:
        read_contained_regular_file(root, (gc.STAGE_DIRECTORY, gc.RECORD_FILENAME), 1024)
    assert excinfo.value.code == "invalid_root"


@pytest.mark.parametrize("flag", ["O_NOFOLLOW", "O_DIRECTORY"])
def test_the_read_fails_closed_without_the_linux_flags(tmp_path, monkeypatch, flag):
    import os

    from backend.secure_remote_read import ContainedReadError, read_contained_regular_file

    run = _record_under(tmp_path)
    monkeypatch.delattr(os, flag)
    with pytest.raises(ContainedReadError) as excinfo:
        read_contained_regular_file(str(run), (gc.STAGE_DIRECTORY, gc.RECORD_FILENAME), 1024 * 1024)
    assert excinfo.value.code == "unsupported_platform"


def test_the_read_fails_closed_without_descriptor_relative_open(tmp_path, monkeypatch):
    import os

    from backend.secure_remote_read import ContainedReadError, read_contained_regular_file

    run = _record_under(tmp_path)
    monkeypatch.setattr(os, "supports_dir_fd", set())
    with pytest.raises(ContainedReadError) as excinfo:
        read_contained_regular_file(str(run), (gc.STAGE_DIRECTORY, gc.RECORD_FILENAME), 1024 * 1024)
    assert excinfo.value.code == "unsupported_platform"


# ------------------------------------------ P1: strict record schema version


@pytest.mark.parametrize(
    "version",
    ["missing", None, 2, 0, "1", 1.0, True, [1]],
    ids=["missing", "null", "unknown-2", "unknown-0", "string", "float", "bool", "list"],
)
def test_a_record_without_the_supported_schema_version_gives_no_diagnostic(tmp_path, version):
    from backend.remote_result_parser import geometry_convergence_summary

    record = _unresolved_record()
    if version == "missing":
        record.pop("schema_version")
    else:
        record["schema_version"] = version
    assert geometry_convergence_summary(record)["status"] == "unavailable"
    _, spec, job_record = _adaptive_job_record(tmp_path / "run")
    _write_record(tmp_path / "run", record)
    result, _, _ = _monitor(job_record)
    assert result["summary"] == "FAILURE" and "geometry_convergence" not in result


def test_the_supported_schema_version_is_still_read():
    from backend.remote_result_parser import GEOMETRY_CONVERGENCE_RECORD_SCHEMA_VERSION, geometry_convergence_summary

    assert GEOMETRY_CONVERGENCE_RECORD_SCHEMA_VERSION == RECORD_SCHEMA_VERSION == 1
    assert geometry_convergence_summary(_unresolved_record())["status"] == "unresolved"


def test_a_stored_v111_workflow_still_validates_when_its_results_are_read():
    from backend.calculations.registry import workflow_spec_from_flow_spec

    for desired_output in ("phonons", PBE_DOS):
        workflow = workflow_spec_from_flow_spec({"workflow_spec": _v111_workflow(desired_output)})
        assert any(gc.stage_convergence_record(stage) == V111_POLICY for stage in workflow.stages)


def test_a_client_cannot_supply_the_record():
    from backend.calculations.registry import CalculationValidationError, validate_user_workflow_spec
    from backend.calculations.models import WorkflowSpec

    workflow = _v111_workflow(PBE_DOS)
    for stage in workflow["stages"]:
        stage["options"].pop("plane_wave_cutoff", None)
    with pytest.raises(CalculationValidationError):
        validate_user_workflow_spec(WorkflowSpec.from_dict(workflow))
