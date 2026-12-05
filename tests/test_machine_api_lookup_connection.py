"""An attempt lookup uses one SSH connection and still reconciles with SLURM on every call.

``GET /api/v1/attempts/{id}`` reads the remote attempt state and then refreshes
the scheduler state. Both now run on one connection (one remote-operation
slot) instead of two. These tests pin the connection count and that nothing
else changed: the same reads in the same order, a SLURM query on every lookup
of a submitted job (terminal or not), requeued jobs reconciled, and the same
errors for an incomplete record, an unreachable or busy POWER, and a failure
during the scheduler query.
"""

from __future__ import annotations

import json

import pytest

import backend.remote_runtime as remote_runtime
from compute_api import execution
from test_machine_api_execution import (  # noqa: F401 - pytest fixtures
    FakePowerRunner,
    attempt_body,
    client,
    get,
    new_id,
    power,
    put,
    state_dir,
    tokens,
)


class RecordingRunner(FakePowerRunner):
    """FakePowerRunner that logs the remote operations of each connection, in order."""

    def connect(self, profile):
        super().connect(profile)
        self.shared.operations.append(("connect", None))

    def close(self):
        self.shared.operations.append(("close", None))
        return super().close()

    def is_file(self, path):
        self.shared.operations.append(("is_file", path.rsplit("/", 1)[-1]))
        return super().is_file(path)

    def read_text(self, path, **kwargs):
        self.shared.operations.append(("read_text", path.rsplit("/", 1)[-1]))
        return super().read_text(path, **kwargs)

    def query_job(self, job_id):
        self.shared.operations.append(("query_job", job_id))
        if getattr(self.shared, "fail_query", False):
            raise RuntimeError("scontrol: error: slurm_load_jobs error: Socket timed out")
        return super().query_job(job_id)


@pytest.fixture
def recording(power, monkeypatch):
    power.operations = []
    monkeypatch.setattr(execution, "RUNNER_FACTORY", lambda: RecordingRunner(power))
    return power


def _submitted(client, tokens, power):
    attempt_id = new_id()
    response = put(client, tokens["runner"], attempt_id, attempt_body(client, tokens, submit=True))
    assert response.status_code == 200, response.text
    power.operations.clear()
    return attempt_id, response.json()["submission"]["job_id"]


def _lookup(client, tokens, power, attempt_id):
    connections = power.connections
    power.operations.clear()
    response = get(client, tokens["runner"], attempt_id)
    return response, power.connections - connections, list(power.operations)


@pytest.mark.parametrize("slurm_state", ["PENDING", "RUNNING", "COMPLETED", "FAILED", "TIMEOUT"])
def test_submitted_lookup_uses_one_connection_and_the_same_reads(client, tokens, recording, slurm_state):
    attempt_id, job_id = _submitted(client, tokens, recording)
    recording.job_states[job_id] = slurm_state
    response, connections, operations = _lookup(client, tokens, recording, attempt_id)
    assert response.status_code == 200, response.text
    assert connections == 1
    # The same reads as before, in the same order, then one close: the attempt
    # state, the authoritative job record, then the scheduler.
    assert operations == [
        ("connect", None),
        ("is_file", f"{attempt_id}.json"),
        ("read_text", f"{attempt_id}.json"),
        ("is_file", f"job_{job_id}.json"),
        ("read_text", f"job_{job_id}.json"),
        ("query_job", job_id),
        ("close", None),
    ]
    assert response.json()["scheduler"]["state"] == slurm_state


def test_prepared_lookup_uses_one_connection_and_no_scheduler_query(client, tokens, recording):
    attempt_id = new_id()
    assert put(client, tokens["runner"], attempt_id, attempt_body(client, tokens, submit=False)).status_code == 200
    response, connections, operations = _lookup(client, tokens, recording, attempt_id)
    assert response.status_code == 200
    assert response.json()["state"] == "prepared"
    assert connections == 1
    assert [op for op, _ in operations] == ["connect", "is_file", "read_text", "close"]


def test_every_lookup_reconciles_with_slurm_including_terminal_and_requeued_jobs(client, tokens, recording):
    attempt_id, job_id = _submitted(client, tokens, recording)
    seen = []
    for slurm_state in ("PENDING", "RUNNING", "COMPLETED", "COMPLETED", "PENDING", "RUNNING", "FAILED", "FAILED"):
        recording.job_states[job_id] = slurm_state
        response, connections, operations = _lookup(client, tokens, recording, attempt_id)
        assert response.status_code == 200 and connections == 1
        assert operations.count(("query_job", job_id)) == 1  # terminal jobs are still queried
        scheduler = response.json()["scheduler"]
        seen.append((scheduler["state"], scheduler["terminal"]))
    assert seen == [
        ("PENDING", False),
        ("RUNNING", False),
        ("COMPLETED", True),
        ("COMPLETED", True),
        ("PENDING", False),  # requeued after a terminal state: reconciled, not frozen
        ("RUNNING", False),
        ("FAILED", True),
        ("FAILED", True),
    ]


def test_scheduler_failure_on_the_shared_connection_is_recorded_as_before(client, tokens, recording):
    attempt_id, job_id = _submitted(client, tokens, recording)
    recording.job_states[job_id] = "COMPLETED"
    assert get(client, tokens["runner"], attempt_id).json()["scheduler"]["terminal"] is True
    recording.fail_query = True
    response, connections, operations = _lookup(client, tokens, recording, attempt_id)
    assert response.status_code == 200
    scheduler = response.json()["scheduler"]
    assert scheduler["available"] is False and scheduler["state"] == "UNKNOWN"
    assert scheduler["terminal"] is True  # the last known terminal flag is kept, as before
    assert connections == 1 and operations[-1] == ("close", None)
    assert "Socket timed out" not in response.text


def test_unreachable_power_is_remote_unavailable(client, tokens, recording, monkeypatch):
    attempt_id, _job_id = _submitted(client, tokens, recording)

    class Unreachable(RecordingRunner):
        def connect(self, profile):
            raise OSError("Connection refused")

    monkeypatch.setattr(execution, "RUNNER_FACTORY", lambda: Unreachable(recording))
    response = get(client, tokens["runner"], attempt_id)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "remote_unavailable"
    assert "refused" not in response.text


def test_busy_remote_limiter_is_remote_busy(client, tokens, recording, monkeypatch):
    attempt_id, _job_id = _submitted(client, tokens, recording)
    limiter = remote_runtime.RemoteOperationLimiter(limit=1, acquire_timeout_s=0.01)
    monkeypatch.setattr(remote_runtime, "_REMOTE_OPERATION_LIMITER", limiter)
    with limiter.slot(operation="held by another request"):
        response = get(client, tokens["runner"], attempt_id)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "remote_busy"
    # With the only slot free, the lookup takes exactly one.
    assert get(client, tokens["runner"], attempt_id).status_code == 200


def test_incomplete_record_is_refused_before_any_connection(client, tokens, recording, state_dir):
    attempt_id, _job_id = _submitted(client, tokens, recording)
    path = state_dir / "attempts" / f"{attempt_id}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["remote"]["attempt_state"] = ""
    path.write_text(json.dumps(record), encoding="utf-8")
    response, connections, operations = _lookup(client, tokens, recording, attempt_id)
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "ledger_inconsistent"
    assert connections == 0 and operations == []
