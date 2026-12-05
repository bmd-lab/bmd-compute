"""The validation kit's ``execution`` profile and ``execution-evidence`` command (scientific execution acceptance).

The kit drives the machine API in-process against the fake POWER and SLURM of
the staging tests; the finished job is a fake run directory
(``uspex_execution_fakes``), the collector runs through a fake ``ssh`` with its
POWER locations mapped into the fake tree, and the evidence is fetched back
with ``tar`` and analysed. Nothing contacts POWER and no job runs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from compute_api import structure_search_monitoring as monitoring
from test_machine_api_execution import power, state_dir, tokens  # noqa: F401 - pytest fixtures
from test_machine_api_structure_search_attempts import search_record
from test_machine_api_structure_search_monitoring import end
from test_machine_api_structure_search_staging import SEARCH_LOGS, WORKSPACE, cluster  # noqa: F401
from test_uspex_acceptance_kit import acceptance_root, attempt_of, step
from test_uspex_staging_validation_kit import (  # noqa: F401 - pytest fixtures
    EVIDENCE_PARENT,
    clean_env,
    kit,
    staged_validation,
)
from uspex_execution_fakes import SHARED_48, Scenario, build_run, install_slurm

EXECUTION_SEARCH = {"min_atoms": 2, "max_atoms": 2, "num_generations": 2, "walltime": "04:00:00"}


@pytest.fixture(autouse=True)
def no_rate_limit(monkeypatch):
    monkeypatch.setattr(monitoring, "MIN_OBSERVATION_INTERVAL_SECONDS", 0)


@pytest.fixture(autouse=True)
def restore_configuration(kit):
    """The kit sets a profile's node settings in this process's backend.config; undo it after each test."""

    yield
    kit.restore_profile_configuration()


@pytest.fixture
def shared_digest(kit, tmp_path, cluster, clean_env, monkeypatch):
    """The fake environment's digest of the approved shared-node search."""

    from backend import config
    from backend.structure_search.planning import StructureSearchPlanRequest, plan_structure_search

    with monkeypatch.context() as patch:
        for name, value in kit.EXECUTION_PROFILES["execution_shared"]["configuration"].items():
            patch.setattr(config, name, value)
        digest = plan_structure_search(StructureSearchPlanRequest(formula="Si", **EXECUTION_SEARCH)).digest
    monkeypatch.setitem(kit.EXECUTION_PROFILES["execution_shared"], "plan_digest", digest)
    return digest


@pytest.fixture
def test_digest(kit, tmp_path, cluster, clean_env, monkeypatch):
    """The fake environment's digest of the approved search (its POTCAR library differs from POWER's)."""

    from backend.structure_search.planning import StructureSearchPlanRequest, plan_structure_search

    digest = plan_structure_search(StructureSearchPlanRequest(formula="Si", **EXECUTION_SEARCH)).digest
    monkeypatch.setattr(kit, "EXECUTION_PLAN_DIGEST", digest)
    monkeypatch.setitem(kit.EXECUTION_PROFILES["execution"], "plan_digest", digest)
    return digest


def execution_root(kit, tmp_path, cluster, clean_env, name="execution", profile="execution"):
    root = tmp_path / name
    kit.setup(root, execution=True if profile == "execution" else profile)
    step(kit, clean_env, "run", root, cluster)
    step(kit, clean_env, "promote", root, cluster)
    return root


def submit(kit, clean_env, root, cluster, *, walltime="04:00:00", attempt=None):
    return step(kit, clean_env, "submit", root, cluster, confirm_attempt=attempt or attempt_of(root),
                confirm_walltime=walltime)


# --- the profile -------------------------------------------------------------------------------------------


def test_the_pinned_digest_is_the_planners_for_the_approved_search(kit):
    """In a clean process the planner gives exactly the pinned digest (the real POTCAR identities)."""

    code = ("from backend.structure_search.planning import StructureSearchPlanRequest as R, plan_structure_search as p;"
            "import json; r = p(R(formula='Si', min_atoms=2, max_atoms=2, num_generations=2, walltime='04:00:00'));"
            "print(json.dumps([r.digest, r.plan.record['resources']['sbatch_directives'],"
            " r.plan.record['runtime']['launch'], r.plan.record['search']['spec']]))")
    environment = {key: value for key, value in os.environ.items() if not key.startswith("BMD_")}
    result = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True,
                            cwd=Path(kit.REPO), env=environment)
    digest, directives, launch, spec = json.loads(result.stdout.strip().splitlines()[-1])
    assert digest == kit.EXECUTION_PLAN_DIGEST == "sha256:1989c888f58012590920ebbf4b5ca31c2d5aa0dd53449cc6bcbe3951b9b4898e"
    assert tuple(directives) == kit.EXECUTION_DIRECTIVES
    assert {key: launch[key] for key in kit.EXECUTION_LAUNCH} == kit.EXECUTION_LAUNCH
    assert {key: spec[key] for key in kit.EXECUTION_SPEC} == kit.EXECUTION_SPEC


def test_setup_records_the_execution_profile(kit, tmp_path, test_digest):
    kit.setup(tmp_path / "root", execution=True)
    profile = kit.acceptance_profile(tmp_path / "root")
    assert profile == {"profile": "execution", "walltime": "04:00:00", "search": EXECUTION_SEARCH,
                       "plan_digest": test_digest}
    assert kit.search_body(tmp_path / "root") == {"formula": "Si", "search": EXECUTION_SEARCH}
    with pytest.raises(SystemExit, match="choose one profile"):
        kit.setup(tmp_path / "both", execution=True, acceptance_walltime="00:15:00")
    marker = json.loads((tmp_path / "root" / "VALIDATION_ROOT.json").read_text())
    marker["acceptance"]["search"]["num_generations"] = 3
    (tmp_path / "root" / "VALIDATION_ROOT.json").write_text(json.dumps(marker))
    with pytest.raises(SystemExit, match="not the approved one"):
        kit.acceptance_profile(tmp_path / "root")


def test_run_refuses_a_plan_that_is_not_the_pinned_one(kit, tmp_path, cluster, clean_env, test_digest,
                                                      monkeypatch):
    root = tmp_path / "execution"
    kit.setup(root, execution=True)
    monkeypatch.setitem(kit.EXECUTION_PROFILES["execution"], "plan_digest", "sha256:" + "0" * 64)
    marker = json.loads((root / "VALIDATION_ROOT.json").read_text())
    marker["acceptance"]["plan_digest"] = "sha256:" + "0" * 64
    (root / "VALIDATION_ROOT.json").write_text(json.dumps(marker))
    with pytest.raises(SystemExit, match="not the approved"):
        step(kit, clean_env, "run", root, cluster)
    assert not (root / "state" / "structure_search" / "attempts").exists() or not list(
        (root / "state" / "structure_search" / "attempts").iterdir())


def test_the_execution_submission_is_the_frozen_four_hour_search(kit, tmp_path, cluster, clean_env, test_digest):
    root = execution_root(kit, tmp_path, cluster, clean_env)
    with pytest.raises(SystemExit, match="--confirm-walltime must be exactly 04:00:00"):
        submit(kit, clean_env, root, cluster, walltime=None)
    with pytest.raises(SystemExit, match="--confirm-walltime must be exactly 04:00:00"):
        submit(kit, clean_env, root, cluster, walltime="00:15:00")
    assert cluster.sbatch_runs == 0
    job = submit(kit, clean_env, root, cluster)
    assert job["profile"] == "execution" and job["walltime"] == "04:00:00" and cluster.sbatch_runs == 1
    directives = cluster.jobs["9001"]["directives"]
    assert (directives["time"], directives["ntasks"], directives["mem"]) == ("04:00:00", "192", "0")
    [check] = sorted((root / "evidence").glob("*-execution_allocation_check.json"))
    recorded = json.loads(check.read_text())
    assert recorded["plan_digest"] == test_digest
    assert recorded["execution"]["spec"] == {"min_atoms": 2, "max_atoms": 2, "num_generations": 2,
                                             "population_size": 10, "initial_population_size": 10,
                                             "stop_criterion": 2, "walltime": "04:00:00"}
    assert recorded["execution"]["launch"] == {"mode": "srun_steps", "parallel_relaxations": 4,
                                               "ranks_per_relaxation": 48}
    assert len(recorded["execution"]["incar_sha256"]) == 5
    with pytest.raises(SystemExit, match="already sent its one submission request"):
        submit(kit, clean_env, root, cluster)
    assert cluster.sbatch_runs == 1


@pytest.mark.parametrize("origin", ["operational", "default"])
def test_attempts_from_other_profiles_are_never_submitted_as_the_execution_test(kit, tmp_path, cluster, clean_env,
                                                                               test_digest, origin):
    if origin == "operational":
        root = acceptance_root(kit, tmp_path, cluster, clean_env)  # the 15-minute profile
    else:
        root = tmp_path / "default"
        staged_validation(kit, root, cluster, clean_env)
        step(kit, clean_env, "promote", root, cluster)
    marker = json.loads((root / "VALIDATION_ROOT.json").read_text())
    marker["acceptance"] = {"profile": "execution", "walltime": "04:00:00", "search": EXECUTION_SEARCH,
                            "plan_digest": test_digest}
    (root / "VALIDATION_ROOT.json").write_text(json.dumps(marker))
    with pytest.raises(SystemExit, match="not the approved execution plan"):
        submit(kit, clean_env, root, cluster)
    assert cluster.sbatch_runs == 0 and not (root / "evidence" / "submission_requested.json").exists()


def test_a_changed_job_script_or_acknowledgement_stops_before_sbatch(kit, tmp_path, cluster, clean_env,
                                                                    test_digest, monkeypatch):
    root = execution_root(kit, tmp_path, cluster, clean_env)
    real = kit.rebuilt_job_script
    monkeypatch.setattr(kit, "rebuilt_job_script",
                        lambda state, attempt: real(state, attempt).replace("#SBATCH --ntasks=192",
                                                                            "#SBATCH --ntasks=96"))
    with pytest.raises(SystemExit, match="resource directives|not the promoted one"):
        submit(kit, clean_env, root, cluster)
    monkeypatch.setattr(kit, "rebuilt_job_script", real)
    path = root / "state" / "structure_search" / "attempts" / f"{attempt_of(root)}.json"
    record = json.loads(path.read_text())
    record["promotion"]["acknowledgement"]["resources"]["sbatch_directives"][3] = "#SBATCH --time=168:00:00"
    path.write_text(json.dumps(record))
    with pytest.raises(SystemExit):
        submit(kit, clean_env, root, cluster)
    assert cluster.sbatch_runs == 0


def test_the_execution_root_keeps_the_cancellation_gate(kit, tmp_path, cluster, clean_env, test_digest):
    root = execution_root(kit, tmp_path, cluster, clean_env)
    submit(kit, clean_env, root, cluster)
    cluster.jobs["9001"]["state"] = "RUNNING"
    with pytest.raises(SystemExit, match="must be exactly"):
        step(kit, clean_env, "cancel", root, cluster, confirm_attempt=attempt_of(root), confirm_job="9002")
    assert cluster.scancel_runs == []
    summary = step(kit, clean_env, "cancel", root, cluster, confirm_attempt=attempt_of(root), confirm_job="9001")
    assert summary["status"] == "command_sent" and cluster.scancel_runs == ["9001"]


# --- execution-evidence, end to end -----------------------------------------------------------------------


FAKE_SSH = r'''#!{python}
import json, os, subprocess, sys
args = sys.argv[1:]
i = 0
while args[i].startswith("-"):
    i += 2 if args[i] == "-o" else 1
assert args[i] == "powerslurm-bmdguest", args
command = " ".join(args[i + 1:])
script = sys.stdin.buffer.read().decode()
if script:
    for old, new in json.loads(os.environ["FAKE_SSH_MAP"]).items():
        assert old in script, old
        script = script.replace(old, new)
completed = subprocess.run(["bash", "-c", command], input=script.encode(), capture_output=True)
sys.stdout.buffer.write(completed.stdout)
sys.stderr.buffer.write(completed.stderr)
sys.exit(completed.returncode)
'''


@pytest.fixture
def finished_root(kit, tmp_path, cluster, clean_env, test_digest, monkeypatch):
    """An execution root whose job ran to its natural end (a fake run), observed to SEARCH_COMPLETED."""

    def make(scenario=None, profile="execution"):
        root = execution_root(kit, tmp_path, cluster, clean_env, profile=profile)
        submit(kit, clean_env, root, cluster)
        attempt = attempt_of(root)
        record = search_record(root / "state", attempt)
        run_dir_on_power = record["staging"]["spec"]["paths"]["run_dir"]
        run = cluster.at(run_dir_on_power)
        incars = {p.name: p.read_text() for p in sorted((run / "search" / "Specific").glob("INCAR_*"))}
        built = build_run(run, identity_run_dir=run_dir_on_power, attempt=attempt, job="9001",
                          plan_digest=record["plan_digest"], scenario=scenario or Scenario(), incars=incars,
                          job_script=(run / "bmd_search_job.sbatch").read_text(),
                          acknowledgement=json.loads((run / "resource_acknowledgement.json").read_text()))
        cluster.jobs["9001"]["start"] = cluster.jobs["9001"]["submit"]
        end(cluster, root / "state", attempt, "9001", (scenario or Scenario()).slurm_state)
        observed = step(kit, clean_env, "observe", root, cluster)
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        ssh = bin_dir / "ssh"
        ssh.write_text(FAKE_SSH.replace("{python}", sys.executable))
        ssh.chmod(0o755)
        install_slurm(bin_dir, tmp_path / "fake_slurm_execution.json", job="9001", sacct=built["sacct"])
        cluster.at(EVIDENCE_PARENT).mkdir(parents=True, exist_ok=True)
        mapping = {"WORKSPACE=/bmd/bmdguest/searches": f"WORKSPACE={cluster.at(WORKSPACE)}",
                   "STATE_DIR=/bmd-db/guest/logs/structure_search/submission_attempts":
                       f"STATE_DIR={cluster.at(SEARCH_LOGS)}/submission_attempts",
                   "PY=/bmd/bmdguest/envs/atomate2_remote/bin/python": f"PY={sys.executable}",
                   f"EVIDENCE_PARENT={EVIDENCE_PARENT}": f"EVIDENCE_PARENT={cluster.at(EVIDENCE_PARENT)}"}
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("FAKE_SSH_MAP", json.dumps(mapping))
        monkeypatch.setenv("FAKE_SLURM_EXECUTION", str(tmp_path / "fake_slurm_execution.json"))
        monkeypatch.setattr(kit, "POWER_EVIDENCE_PARENT", str(cluster.at(EVIDENCE_PARENT)))
        return root, observed

    return make


def test_execution_evidence_end_to_end(kit, finished_root):
    root, observed = finished_root()
    assert observed["state"] == "SEARCH_COMPLETED" and observed["terminal"]["state"] == "SEARCH_COMPLETED"
    assert kit.execution_evidence(root, proc=root / "no-proc") == 0
    report = json.loads((root / "execution_analysis_01.json").read_text())
    assert report["result"] == "PASSED" and report["classification"] == "natural_completion", report["checks"]
    assert report["findings"]["diamond"]["found"] is True and report["findings"]["diamond"]["required"] is False
    evidence = root / "execution_evidence_01"
    assert (evidence / "files" / "search" / "results1" / "Individuals").is_file()
    assert not [p for p in evidence.rglob("*") if p.name.startswith(("POTCAR", "OUTCAR", "WAVECAR", "vasprun"))]
    target = kit.archive(root)  # also checks every member for tokens and POTCAR text
    with tarfile.open(target) as tar:
        names = tar.getnames()
    assert any(name.endswith("execution_analysis_01.json") for name in names)
    assert any(name.endswith("execution_evidence_01/step_logs.json") for name in names)


def test_execution_evidence_reports_a_failed_analysis(kit, finished_root):
    root, _ = finished_root(Scenario(energy_offsets={5: 0.05}))
    assert kit.execution_evidence(root, proc=root / "no-proc") == 1
    report = json.loads((root / "execution_analysis_01.json").read_text())
    assert report["result"] == "FAILED" and "listed_energies" in report["failed"]


def test_execution_evidence_needs_an_ended_execution_attempt(kit, tmp_path, cluster, clean_env, test_digest):
    root = execution_root(kit, tmp_path, cluster, clean_env)
    with pytest.raises(SystemExit, match="not one of"):
        kit.execution_evidence(root, proc=root / "no-proc")
    (tmp_path / "other").mkdir()
    operational = acceptance_root(kit, tmp_path / "other", cluster, clean_env)
    with pytest.raises(SystemExit, match="not set up for an execution acceptance"):
        kit.execution_evidence(operational, proc=operational / "no-proc")


def test_fetch_refuses_an_unexpected_evidence_directory(kit, tmp_path):
    for remote in ("/etc", "/bmd-db/guest/validation/../logs", "/bmd-db/guest/validation/uspex_staging_4c_x_y",
                   "/bmd/bmdguest/searches/uspex_execution_4d_20261120T100000Z_c0ffee00_1"):
        with pytest.raises(SystemExit, match="unexpected evidence directory"):
            kit.fetch_power_directory(remote, tmp_path / "target")


# --- the shared-node profile (3 x 16 ranks, 48 CPUs, --mem=32G) ----------------------------------------------


def test_the_pinned_shared_digest_is_the_planners_for_the_approved_settings(kit):
    """In a clean process, with the profile's settings as configuration, the planner gives the pinned digest."""

    definition = kit.EXECUTION_PROFILES["execution_shared"]
    code = ("from backend.structure_search.planning import StructureSearchPlanRequest as R, plan_structure_search as p;"
            "from backend.structure_search.job import resource_request_sha256 as h;"
            "import json; r = p(R(formula='Si', min_atoms=2, max_atoms=2, num_generations=2, walltime='04:00:00'));"
            "print(json.dumps([r.digest, h(r.plan), r.plan.record['resources']['sbatch_directives'],"
            " r.plan.record['resources']['request'], r.plan.record['runtime']['launch']]))")
    environment = {key: value for key, value in os.environ.items() if not key.startswith("BMD_")}
    environment.update({"BMD_SEARCH_PARALLEL_RELAXATIONS": "3", "BMD_SEARCH_RANKS_PER_RELAXATION": "16",
                        "BMD_SEARCH_EXCLUSIVE_NODE": "false", "BMD_SEARCH_JOB_MEMORY": "32G"})
    result = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True,
                            cwd=Path(kit.REPO), env=environment)
    digest, resources_sha256, directives, request, launch = json.loads(result.stdout.strip().splitlines()[-1])
    assert digest == definition["plan_digest"] == "sha256:0b3b09de2b115cc8a72ea43b2e22ac5db2545e0d5012ff7057a0b6cbc8469e79"
    assert resources_sha256 == definition["resources_sha256"]
    assert tuple(directives) == definition["directives"] and "#SBATCH --exclusive" not in directives
    assert {key: request[key] for key in definition["request"]} == definition["request"]
    assert {key: launch[key] for key in definition["launch"]} == definition["launch"]
    assert definition["configuration"] == {
        "STRUCTURE_SEARCH_LAUNCH_MODE": "srun_steps", "STRUCTURE_SEARCH_PARALLEL_RELAXATIONS": 3,
        "STRUCTURE_SEARCH_RANKS_PER_RELAXATION": 16, "STRUCTURE_SEARCH_EXCLUSIVE_NODE": False,
        "STRUCTURE_SEARCH_JOB_MEMORY": "32G"}


def test_setup_records_the_shared_profile_and_refuses_a_tampered_one(kit, tmp_path, shared_digest):
    kit.setup(tmp_path / "root", execution="execution_shared")
    assert kit.acceptance_profile(tmp_path / "root") == {
        "profile": "execution_shared", "walltime": "04:00:00", "search": EXECUTION_SEARCH, "plan_digest": shared_digest}
    marker = json.loads((tmp_path / "root" / "VALIDATION_ROOT.json").read_text())
    assert marker["acceptance"]["request"] == {"nodes": 1, "ntasks": 48, "exclusive": False, "mem": "32G"}
    marker["acceptance"]["launch"]["ranks_per_relaxation"] = 48
    (tmp_path / "root" / "VALIDATION_ROOT.json").write_text(json.dumps(marker))
    with pytest.raises(SystemExit, match="not the approved one"):
        kit.acceptance_profile(tmp_path / "root")
    with pytest.raises(SystemExit, match="choose --execution or --execution-shared"):
        kit.main(["setup", str(tmp_path / "both"), "--execution", "--execution-shared"])
    assert not (tmp_path / "both").exists()


def test_the_shared_submission_is_the_frozen_48_core_request(kit, tmp_path, cluster, clean_env, shared_digest):
    from backend import config

    root = tmp_path / "shared"
    kit.setup(root, execution="execution_shared")
    first = step(kit, clean_env, "run", root, cluster)
    resumed = step(kit, clean_env, "run", root, cluster)  # an interrupted run resumes the same attempt and plan
    assert first["attempt_id"] == resumed["attempt_id"] and resumed["plan_digest"] == shared_digest
    assert config.STRUCTURE_SEARCH_RANKS_PER_RELAXATION == 16  # set in the kit's own process only
    step(kit, clean_env, "promote", root, cluster)
    with pytest.raises(SystemExit, match="--confirm-walltime must be exactly 04:00:00"):
        submit(kit, clean_env, root, cluster, walltime=None)
    job = submit(kit, clean_env, root, cluster)
    assert job["profile"] == "execution_shared" and cluster.sbatch_runs == 1
    directives = cluster.jobs["9001"]["directives"]
    assert (directives["time"], directives["ntasks"], directives["mem"]) == ("04:00:00", "48", "32G")
    attempt = attempt_of(root)
    run_dir = search_record(root / "state", attempt)["staging"]["spec"]["paths"]["run_dir"]
    script = (cluster.at(run_dir) / "bmd_search_job.sbatch").read_text()  # the promoted script on POWER
    assert "#SBATCH --exclusive" not in script and "#SBATCH --ntasks=48" in script
    [check] = sorted((root / "evidence").glob("*-execution_allocation_check.json"))
    recorded = json.loads(check.read_text())
    assert recorded["plan_digest"] == shared_digest
    assert recorded["execution"]["launch"] == {"mode": "srun_steps", "parallel_relaxations": 3,
                                               "ranks_per_relaxation": 16}
    assert recorded["execution"]["request"] == {"nodes": 1, "ntasks": 48, "exclusive": False, "mem": "32G"}
    assert recorded["execution"]["resources_sha256"] == kit.EXECUTION_PROFILES["execution_shared"]["resources_sha256"]
    assert len(recorded["execution"]["incar_sha256"]) == 5
    expected = kit.execution_expected(root, attempt, "9001")
    assert (expected["parallel"], expected["ranks"], expected["ncpus"], expected["exclusive"],
            expected["job_memory"], expected["walltime"]) == (3, 16, 48, False, "32G", "04:00:00")
    kit.restore_profile_configuration()
    assert config.STRUCTURE_SEARCH_RANKS_PER_RELAXATION == 48


def test_the_shared_and_exclusive_incar_ladders_are_identical(kit, tmp_path, cluster, clean_env, test_digest,
                                                              shared_digest):
    shared = execution_root(kit, tmp_path, cluster, clean_env, name="shared", profile="execution_shared")
    kit.restore_profile_configuration()
    exclusive = execution_root(kit, tmp_path, cluster, clean_env, name="exclusive")

    def incars(root):
        [path] = (root / "state" / "structure_search" / "preparations" / attempt_of(root)).rglob("search_plan.json")
        record = json.loads(path.read_text())
        record = record.get("record", record)
        return {name: row["sha256"] for name, row in record["incar_files"].items()}

    assert incars(shared) == incars(exclusive) and len(incars(shared)) == 5


def test_execution_evidence_end_to_end_on_a_shared_node(kit, finished_root, shared_digest):
    root, observed = finished_root(Scenario(**SHARED_48), profile="execution_shared")
    assert observed["state"] == "SEARCH_COMPLETED"
    assert kit.execution_evidence(root, proc=root / "no-proc") == 0
    report = json.loads((root / "execution_analysis_01.json").read_text())
    assert report["result"] == "PASSED", report["checks"]
    allocation = next(c for c in report["checks"] if c["check"] == "allocation")["detail"]
    assert allocation["expected_ncpus"] == 48 and allocation["exclusive_requested"] is False


def test_a_shared_run_with_a_192_core_record_fails_its_analysis(kit, finished_root, shared_digest):
    root, _ = finished_root(Scenario(), profile="execution_shared")  # the job looked like the 4 x 48 one
    assert kit.execution_evidence(root, proc=root / "no-proc") == 1
    report = json.loads((root / "execution_analysis_01.json").read_text())
    assert "allocation" in report["failed"]


# --- the seeded profiles: T1a and the blind Si8 benchmark replicates (frozen 5 Dec 2026) ----------------------

FROZEN_SI_LADDER = {
    "INCAR_1": "6e4749b2427f50073aab33a5d1e5b19e4cd2222a182b2ddd258ba13ffdab50d5",
    "INCAR_2": "3fdfff7bde3712b3185ae2a21c10b36c5eddfce284e0662eaafc101150238b09",
    "INCAR_3": "48fe4194602f06dc5813d67efb60611315a541d56e532bf9336495648283c166",
    "INCAR_4": "e0c6e6f3fa870ed266dae9f31b813a3734f4a3376f1ceb0ab86b03cef3f2fe38",
    "INCAR_5": "d0c740ca0955a357ad5d2bd6d674b7cb01d156549dc821b388fd313bc447b060",
}
SEEDED = {
    "t1a_seed": (20261126, "sha256:6cafa03534d1e11d70a7cf77a79d4a8a16ab857cc468be0c873288af23e96082"),
    "si8_blind_r1": (20261126, "sha256:fd14fa448d84117a6ee71e5237bb96a163d6d02ff5021a0cf7c37042706f68e7"),
    "si8_blind_r2": (20261127, "sha256:8dafd0e10527154453c67aa45347d1cfad3824dba8927045f607ca7dc3c2f717"),
    "si8_blind_r3": (20261128, "sha256:4ae0dbc647392baa03a0c6596755f60da3ce6f926b5d1acaf898a59b58daa483"),
}


def test_the_seeded_profiles_are_the_planners_frozen_plans(kit):
    """In a clean process, with the shared-node settings, each pinned digest is the planner's; the ladder is frozen."""

    probe = r"""
import hashlib, json, sys
from backend.structure_search.planning import StructureSearchPlanRequest as R, plan_structure_search as p
from backend.structure_search.job import resource_request_sha256 as h
from backend.structure_search.search_plan import render_prepared_files
out = {}
for name, search in json.loads(sys.argv[1]).items():
    plan = p(R(formula="Si", **search)).plan
    files = render_prepared_files(plan, bridge_path="/bmd/placeholder/bmd_bridge.sh", generator={})
    out[name] = [plan.digest, h(plan), plan.record["resources"]["sbatch_directives"], plan.record["resources"]["request"],
                 plan.record["runtime"]["launch"], plan.record["search"]["spec"],
                 {k: v["sha256"] for k, v in plan.record["incar_files"].items()},
                 {k: hashlib.sha256(v).hexdigest() for k, v in files.items() if k.startswith("Specific/")},
                 files["INPUT.txt"].decode()]
print(json.dumps(out))
"""
    searches = {name: kit.EXECUTION_PROFILES[name]["search"] for name in SEEDED}
    environment = {key: value for key, value in os.environ.items() if not key.startswith("BMD_")}
    environment.update({"BMD_SEARCH_PARALLEL_RELAXATIONS": "3", "BMD_SEARCH_RANKS_PER_RELAXATION": "16",
                        "BMD_SEARCH_EXCLUSIVE_NODE": "false", "BMD_SEARCH_JOB_MEMORY": "32G"})
    result = subprocess.run([sys.executable, "-W", "ignore", "-c", probe, json.dumps(searches)], capture_output=True,
                            text=True, cwd=Path(kit.REPO), env=environment)
    found = json.loads(result.stdout.strip().splitlines()[-1])
    for name, (seed, digest) in SEEDED.items():
        definition = kit.EXECUTION_PROFILES[name]
        plan_digest, resources, directives, request, launch, spec, ladder, files, input_txt = found[name]
        assert plan_digest == definition["plan_digest"] == digest, name
        assert resources == definition["resources_sha256"], name
        assert tuple(directives) == definition["directives"], name
        assert "#SBATCH --exclude=compute-0-[332-333],compute-0-270" in directives
        assert f"#SBATCH --time={definition['walltime']}" in directives
        assert {key: request[key] for key in definition["request"]} == definition["request"]
        assert {key: launch[key] for key in definition["launch"]} == definition["launch"]
        assert {key: spec.get(key) for key in definition["spec"]} == definition["spec"]
        assert ladder == FROZEN_SI_LADDER and files == {f"Specific/{k}": v for k, v in FROZEN_SI_LADDER.items()}
        assert input_txt.count("fixRndSeed") == 1 and f"\n{seed} : fixRndSeed\n" in input_txt
        for forbidden in ("Latticevalues", "symmetries", "fitLimit", "stopFitness", "Seeds"):
            assert forbidden not in input_txt
    for replicate in ("si8_blind_r1", "si8_blind_r2", "si8_blind_r3"):
        spec = kit.EXECUTION_PROFILES[replicate]["spec"]
        assert (spec["population_size"], spec["initial_population_size"], spec["stop_criterion"],
                spec["num_generations"], spec["walltime"]) == (20, 20, 8, 30, "72:00:00")
    t1a = kit.EXECUTION_PROFILES["t1a_seed"]
    shared = kit.EXECUTION_PROFILES["execution_shared"]
    assert {key: value for key, value in t1a["spec"].items() if key != "random_seed"} == shared["spec"]


def test_the_seeded_profiles_are_recorded_and_exclusive_of_other_flags(kit, tmp_path):
    kit.setup(tmp_path / "r1", execution="si8_blind_r1")
    profile = kit.acceptance_profile(tmp_path / "r1")
    assert profile["profile"] == "si8_blind_r1" and profile["walltime"] == "72:00:00"
    assert profile["search"] == {"min_atoms": 8, "max_atoms": 8, "num_generations": 30, "walltime": "72:00:00",
                                 "excluded_nodes": "compute-0-270", "random_seed": 20261126}
    assert kit.search_body(tmp_path / "r1") == {"formula": "Si", "search": profile["search"]}
    marker = json.loads((tmp_path / "r1" / "VALIDATION_ROOT.json").read_text())
    marker["acceptance"]["search"]["random_seed"] = 20261127
    (tmp_path / "r1" / "VALIDATION_ROOT.json").write_text(json.dumps(marker))
    with pytest.raises(SystemExit, match="not the approved one"):
        kit.acceptance_profile(tmp_path / "r1")
    with pytest.raises(SystemExit, match="choose one of"):
        kit.main(["setup", str(tmp_path / "both"), "--execution-shared", "--profile", "si8_blind_r2"])
    assert not (tmp_path / "both").exists()
    kit.main(["setup", str(tmp_path / "t1a_a"), "--profile", "t1a_seed"])
    kit.main(["setup", str(tmp_path / "t1a_b"), "--profile", "t1a_seed"])
    assert kit.acceptance_profile(tmp_path / "t1a_a") == kit.acceptance_profile(tmp_path / "t1a_b")


@pytest.mark.parametrize("profile", ["si8_blind_r1", "t1a_seed"])
def test_a_seeded_submission_is_the_frozen_request(kit, tmp_path, cluster, clean_env, monkeypatch, profile):
    from backend import config
    from backend.structure_search.planning import StructureSearchPlanRequest, plan_structure_search

    definition = kit.EXECUTION_PROFILES[profile]
    with monkeypatch.context() as patch:  # the fake environment's POTCAR library gives its own digest
        for name, value in definition["configuration"].items():
            patch.setattr(config, name, value)
        digest = plan_structure_search(StructureSearchPlanRequest(formula="Si", **definition["search"])).digest
    monkeypatch.setitem(definition, "plan_digest", digest)
    root = tmp_path / profile
    kit.setup(root, execution=profile)
    step(kit, clean_env, "run", root, cluster)
    step(kit, clean_env, "promote", root, cluster)
    walltime = definition["walltime"]
    with pytest.raises(SystemExit, match=f"--confirm-walltime must be exactly {walltime}"):
        submit(kit, clean_env, root, cluster, walltime="04:00:00" if walltime != "04:00:00" else "72:00:00")
    job = submit(kit, clean_env, root, cluster, walltime=walltime)
    assert job["profile"] == profile and cluster.sbatch_runs == 1
    directives = cluster.jobs["9001"]["directives"]
    assert (directives["time"], directives["ntasks"], directives["mem"]) == (walltime, "48", "32G")
    attempt = attempt_of(root)
    run_dir = search_record(root / "state", attempt)["staging"]["spec"]["paths"]["run_dir"]
    script = (cluster.at(run_dir) / "bmd_search_job.sbatch").read_text()
    assert "#SBATCH --exclude=compute-0-[332-333],compute-0-270" in script and "#SBATCH --exclusive" not in script
    input_txt = next(cluster.at(run_dir).rglob("INPUT.txt")).read_text()
    assert f"\n{definition['search']['random_seed']} : fixRndSeed\n" in input_txt
    [check] = sorted((root / "evidence").glob("*-execution_allocation_check.json"))
    recorded = json.loads(check.read_text())["execution"]
    assert recorded["spec"] == definition["spec"]
    assert len(recorded["incar_sha256"]) == 5  # the fake POTCAR library sets other cutoffs; the real ladder is pinned above
    expected = kit.execution_expected(root, attempt, "9001")
    assert (expected["generations"], expected["cell_atoms"], expected["walltime"]) == (
        definition["search"]["num_generations"], definition["search"]["min_atoms"], walltime)
