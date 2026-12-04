"""Tests for the BMD Guest transport relay (guest_relay/).

No network, no ssh and no POWER: the relay's single subprocess call is replaced
by a fake that records what would have been sent.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from compute_api import auth
from guest_relay import app as relay

REPO = Path(__file__).resolve().parents[1]
REAL_SPAWN = relay._spawn
BODY = b'{"name": "POLICY.md"}'


def _write_private(path: Path, document) -> Path:
    path.write_text(json.dumps(document))
    path.chmod(0o600)
    return path


def _entry(principal: str, scopes: list[str], enabled: bool = True):
    token, token_id, verifier = auth.generate_token()
    return token, {"principal": principal, "token_id": token_id, "verifier": verifier, "scopes": scopes,
                   "enabled": enabled}


class _FakeStdin:
    def __init__(self):
        self.data, self.closed = b"", False

    def write(self, data):
        self.data += data

    async def drain(self):
        return None

    def close(self):
        self.closed = True


class _FakeStdout:
    def __init__(self, data):
        self.data = data

    async def read(self, n):
        chunk, self.data = self.data[:n], self.data[n:]
        return chunk


class FakeProcess:
    """Stands in for ssh in the protocol tests. Real child processes are used for the
    size, timeout and cancellation tests below."""

    pid = 2 ** 30                     # never a real process group, should cleanup ever be attempted

    def __init__(self, stdout=b'{"text": "verbatim"}\n', returncode=0):
        self.stdin, self.stdout, self.final_code = _FakeStdin(), _FakeStdout(stdout), returncode
        self.returncode = None

    @property
    def received(self):
        return self.stdin.data

    async def wait(self):
        self.returncode = self.final_code
        return self.returncode


@pytest.fixture
def relay_env(tmp_path, monkeypatch):
    agent_token, agent = _entry("lee.claude", [])
    other_token, other = _entry("lee.codex", [])
    compute_token, compute = _entry("lee-execution", ["plan", "read", "prepare", "submit"])
    disabled_token, disabled = _entry("old.agent", [], enabled=False)
    tokens = _write_private(tmp_path / "relay_tokens.json", {
        "schema": auth.TOKENS_FILE_SCHEMA, "schema_version": auth.TOKENS_FILE_SCHEMA_VERSION,
        "principals": [agent, other, compute, disabled]})
    config = {"tokens_file": str(tokens), "ssh_key": "/home/svc/.ssh/bmd_guest_relay",
              "known_hosts": "/home/svc/.ssh/bmd_guest_relay_known_hosts", "target": "bmdguest@power.example",
              "words": ["onboard", "document"], "max_concurrent": 2, "timeout_seconds": 30}
    path = _write_private(tmp_path / "relay.json", config)
    monkeypatch.setenv(relay.CONFIG_ENV, str(path))
    spawned = []

    def use(process):
        async def spawn(argv):
            spawned.append(argv)
            return process
        monkeypatch.setattr(relay, "_spawn", spawn)
        return process

    use(FakeProcess())
    client = TestClient(relay.create_app())

    def set_config(**changes):
        _write_private(path, {**config, **changes})

    return {"client": client, "agent": agent_token, "other": other_token, "compute": compute_token,
            "disabled": disabled_token, "spawned": spawned, "use": use, "set_config": set_config}


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


def _post(env, word, token=None, body=BODY, content_type="application/json"):
    headers = {"Content-Type": content_type} if content_type else {}
    if token:
        headers.update(_auth(token))
    return env["client"].post(f"/guest/v1/{word}", content=body, headers=headers)


# --- separation from BMD Compute -------------------------------------------------------------

def test_only_guest_routes_exist():
    paths = {route.path for route in relay.create_app().routes}
    assert paths == {"/guest/v1/identity", "/guest/v1/{word}", "/guest/v1/enrol", "/guest/v1/enrol/poll"}


def test_relay_imports_nothing_from_compute_but_auth():
    code = ("import sys, guest_relay.app; "
            "print(sorted(m for m in sys.modules if m == 'main' or m.split('.')[0] in ('backend', 'compute_api')))")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "['compute_api', 'compute_api.auth']"


def test_compute_routes_and_docs_are_absent(relay_env):
    client = relay_env["client"]
    for path in ("/api/v1/identity", "/api/v1/plans", "/openapi.json", "/docs", "/", "/guest/v1/submit"):
        assert client.get(path, headers=_auth(relay_env["agent"])).status_code in (404, 405)
        assert client.post(path, headers=_auth(relay_env["agent"])).status_code in (404, 405)
    assert relay_env["spawned"] == []


# --- authentication: one identity per agent; Compute tokens refused ----------------------------

def test_identity_names_the_authenticated_agent(relay_env):
    for key, principal in (("agent", "lee.claude"), ("other", "lee.codex")):
        reply = relay_env["client"].get("/guest/v1/identity", headers=_auth(relay_env[key]))
        assert reply.status_code == 200
        assert reply.json() == {"api_version": relay.API, "principal": principal,
                                "operations": ["document", "onboard"]}
    assert relay_env["spawned"] == []


def test_missing_wrong_disabled_or_scientific_tokens_are_refused(relay_env):
    client = relay_env["client"]
    assert client.get("/guest/v1/identity").status_code == 401
    assert client.get("/guest/v1/identity", headers=_auth("bmdc1.abcdefgh." + "A" * 43)).status_code == 401
    assert client.get("/guest/v1/identity", headers=_auth(relay_env["disabled"])).status_code == 401
    reply = _post(relay_env, "onboard", relay_env["compute"], body=b"", content_type=None)
    assert reply.status_code == 403 and reply.json()["error"]["code"] == "scientific_token_refused"
    assert client.get("/guest/v1/identity?token=x", headers=_auth(relay_env["agent"])).status_code == 400
    assert relay_env["spawned"] == []


def test_each_request_carries_its_own_authenticated_principal(relay_env):
    _post(relay_env, "document", relay_env["agent"])
    _post(relay_env, "document", relay_env["other"])
    assert [argv[-1] for argv in relay_env["spawned"]] == ["document lee.claude", "document lee.codex"]


# --- the one POWER command ---------------------------------------------------------------------

def test_power_command_is_fixed_restricted_ssh(relay_env):
    _post(relay_env, "onboard", relay_env["agent"], body=b"", content_type=None)
    argv = relay_env["spawned"][0]
    assert argv[:4] == ["/usr/bin/ssh", "-F", "none", "-T"]
    options = {argv[i + 1] for i, a in enumerate(argv) if a == "-o"}
    assert {"BatchMode=yes", "IdentitiesOnly=yes", "IdentityAgent=none", "StrictHostKeyChecking=yes",
            "GlobalKnownHostsFile=/dev/null", "ClearAllForwardings=yes", "ForwardAgent=no",
            "PermitLocalCommand=no", "RequestTTY=no",
            "UserKnownHostsFile=/home/svc/.ssh/bmd_guest_relay_known_hosts"} <= options
    assert argv[-4:] == ["/home/svc/.ssh/bmd_guest_relay", "--", "bmdguest@power.example", "onboard lee.claude"]
    assert relay.SSH_ENV == {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8"}


# --- no interpretation: bytes in, bytes out ----------------------------------------------------

def test_body_and_reply_pass_through_unchanged(relay_env):
    process = relay_env["use"](FakeProcess(stdout=b"\x00not json\xff"))
    raw = b'{"message": "caf\xc3\xa9", "conversation": [] } trailing-not-json'
    reply = _post(relay_env, "document", relay_env["agent"], body=raw)
    assert process.received == raw and process.stdin.closed
    assert reply.status_code == 200 and reply.content == b"\x00not json\xff"
    assert reply.headers["cache-control"] == "no-store"


def test_onboard_takes_no_body_and_returns_text(relay_env):
    relay_env["use"](FakeProcess(stdout=b"BMD Guest onboarding for participant lee.claude\n"))
    reply = _post(relay_env, "onboard", relay_env["agent"], body=b"", content_type=None)
    assert reply.status_code == 200 and reply.headers["content-type"].startswith("text/plain")
    assert _post(relay_env, "onboard", relay_env["agent"], body=b"x").status_code == 400


def test_size_and_media_type_limits_apply_before_power(relay_env):
    big = b"x" * (relay.MAX_BODY_BYTES + 1)
    assert _post(relay_env, "document", relay_env["agent"], body=big).status_code == 413
    assert _post(relay_env, "document", relay_env["agent"], content_type="text/plain").status_code == 415
    assert relay_env["spawned"] == []


# --- ask stays off until enabled; operations limited by configuration -------------------------

def test_ask_is_disabled_unless_configured(relay_env):
    message = b'{"message": "hello", "conversation": []}'
    reply = _post(relay_env, "ask", relay_env["agent"], body=message)
    assert reply.status_code == 403 and reply.json()["error"]["code"] == "operation_disabled"
    assert relay_env["spawned"] == []
    relay_env["set_config"](words=["onboard", "document", "ask"])
    assert _post(relay_env, "ask", relay_env["agent"], body=message).status_code == 200
    assert relay_env["spawned"][-1][-1] == "ask lee.claude"


# --- failures are typed; nothing is retried or substituted -------------------------------------

def test_guest_errors_are_typed(relay_env):
    relay_env["use"](FakeProcess(stdout=b'{"error": "guest_unavailable"}\n', returncode=1))
    reply = _post(relay_env, "document", relay_env["agent"])
    assert reply.status_code == 502 and reply.content == b'{"error": "guest_unavailable"}\n'
    relay_env["use"](FakeProcess(stdout=b"", returncode=255))
    assert _post(relay_env, "document", relay_env["agent"]).json()["error"]["code"] == "guest_unreachable"
    assert relay_env["client"].app.state.relay_active == 0


def test_busy_relay_refuses_instead_of_queueing(relay_env):
    app = relay.create_app()
    app.state.relay_active = 2                       # max_concurrent in the fixture
    reply = TestClient(app).post("/guest/v1/document", content=BODY,
                                 headers={"Content-Type": "application/json", **_auth(relay_env["agent"])})
    assert reply.status_code == 503 and reply.json()["error"]["code"] == "relay_busy"
    assert relay_env["spawned"] == []


# --- real child processes: size limit while reading, timeout and cancellation clean-up -----------

CHILD = textwrap.dedent("""
    import os, subprocess, sys, time
    grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    with open(sys.argv[1] + ".tmp", "w") as handle:
        handle.write("%d %d" % (os.getpid(), grandchild.pid))
    os.rename(sys.argv[1] + ".tmp", sys.argv[1])
    request = sys.stdin.buffer.read()
    if sys.argv[2] == "echo":
        sys.stdout.buffer.write(request)
        grandchild.kill(); grandchild.wait()
        sys.exit(0)
    if sys.argv[2] == "flood":                   # a reply three times the cap, then no end
        chunk = b"x" * 65536
        for _ in range(3 * 4 * 1024 * 1024 // 65536):
            sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
    time.sleep(120)                              # never answers
""")


@pytest.fixture
def child(tmp_path):
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    pidfile = tmp_path / "pids"

    def argv(mode):
        return [sys.executable, "-I", str(script), str(pidfile), mode]

    def pids():
        return tuple(int(x) for x in pidfile.read_text().split())

    return {"argv": argv, "pidfile": pidfile, "pids": pids}


def _state(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return None                                # gone (reaped)


def _assert_group_ended(pids):
    child_pid, grandchild_pid = pids
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and _state(grandchild_pid) not in (None, "Z"):
        time.sleep(0.02)
    assert _state(child_pid) is None, "the relay's child was not reaped"
    assert _state(grandchild_pid) in (None, "Z"), "a process in the child's group survived"


def test_oversized_reply_is_refused_while_reading(relay_env, child, monkeypatch):
    relay_env["set_config"](timeout_seconds=10)    # a reader that waited for the end would time out instead
    monkeypatch.setattr(relay, "_spawn", REAL_SPAWN)
    monkeypatch.setattr(relay, "ssh_argv", lambda config, word, principal: child["argv"]("flood"))
    started = time.monotonic()
    reply = _post(relay_env, "document", relay_env["agent"])
    assert reply.status_code == 502 and reply.json()["error"]["code"] == "reply_too_large"
    assert time.monotonic() - started < 5          # cut off at the cap, without waiting for an end
    _assert_group_ended(child["pids"]())
    assert relay_env["client"].app.state.relay_active == 0


def test_reply_cap_bounds_buffering():
    async def scenario():
        reader = asyncio.StreamReader()
        reader.feed_data(b"x" * (relay.MAX_REPLY_BYTES + 1))
        reader.feed_eof()
        consumed = []
        original = reader.read

        async def read(n):
            chunk = await original(n)
            consumed.append(len(chunk))
            return chunk
        reader.read = read
        with pytest.raises(relay.RelayError) as error:
            await relay._read_limited(reader, relay.MAX_REPLY_BYTES)
        assert error.value.code == "reply_too_large"
        assert sum(consumed) <= relay.MAX_REPLY_BYTES + 64 * 1024
    asyncio.run(scenario())


def test_timeout_kills_and_reaps_the_process_group(child):
    with pytest.raises(relay.RelayError) as error:
        asyncio.run(relay.exchange(child["argv"]("silent"), b"{}", timeout=1))
    assert error.value.status_code == 504 and error.value.code == "guest_timeout"
    _assert_group_ended(child["pids"]())


def test_cancellation_kills_and_reaps_the_process_group(child):
    async def scenario():
        task = asyncio.ensure_future(relay.exchange(child["argv"]("silent"), b"{}", timeout=60))
        while not child["pidfile"].exists():
            await asyncio.sleep(0.02)
        task.cancel()                              # what a client disconnect does to the request
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(scenario())
    _assert_group_ended(child["pids"]())


def test_normal_exchange_with_a_real_process(relay_env, child, monkeypatch):
    monkeypatch.setattr(relay, "_spawn", REAL_SPAWN)
    monkeypatch.setattr(relay, "ssh_argv", lambda config, word, principal: child["argv"]("echo"))
    reply = _post(relay_env, "document", relay_env["agent"], body=b'{"name": "POLICY.md"}')
    assert reply.status_code == 200 and reply.content == b'{"name": "POLICY.md"}'
    _assert_group_ended(child["pids"]())


# --- configuration fails closed ----------------------------------------------------------------

@pytest.mark.parametrize("change", [
    {"words": ["onboard", "plan"]}, {"words": []}, {"target": "bmdguest@host; rm -rf /"},
    {"ssh_key": "relative/key"}, {"max_concurrent": 0}, {"timeout_seconds": 5}, {"extra": 1},
])
def test_bad_configuration_refuses_everything(relay_env, change):
    relay_env["set_config"](**change)
    reply = relay_env["client"].get("/guest/v1/identity", headers=_auth(relay_env["agent"]))
    assert reply.status_code == 503 and reply.json()["error"]["code"] == "relay_not_configured"


def test_readable_configuration_is_refused(relay_env):
    os.chmod(os.environ[relay.CONFIG_ENV], 0o644)
    assert relay_env["client"].get("/guest/v1/identity", headers=_auth(relay_env["agent"])).status_code == 503


def test_missing_configuration_is_refused(relay_env, monkeypatch):
    monkeypatch.delenv(relay.CONFIG_ENV)
    assert relay_env["client"].get("/guest/v1/identity", headers=_auth(relay_env["agent"])).status_code == 503


# --- logs never contain content or credentials -------------------------------------------------

def test_logs_carry_metadata_only(relay_env, caplog):
    secret_reply = b'{"advice": {"text": "REPLY-CONTENT-123"}}'
    relay_env["use"](FakeProcess(stdout=secret_reply))
    caplog.set_level(logging.INFO, logger="guest_relay")
    _post(relay_env, "document", relay_env["agent"], body=b'{"name": "REQUEST-CONTENT-456"}')
    _post(relay_env, "document", relay_env["compute"])
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "principal=lee.claude operation=document status=200" in text
    for leaked in ("REQUEST-CONTENT-456", "REPLY-CONTENT-123", relay_env["agent"], relay_env["compute"], "bmdc1."):
        assert leaked not in text


def test_unexpected_failure_logs_only_the_exception_type(relay_env, caplog, monkeypatch):
    async def explode(argv):
        raise RuntimeError("would-leak REQUEST-CONTENT")
    monkeypatch.setattr(relay, "_spawn", explode)
    caplog.set_level(logging.INFO, logger="guest_relay")
    reply = _post(relay_env, "document", relay_env["agent"])
    assert reply.status_code == 500 and reply.json()["error"]["code"] == "relay_error"
    assert "would-leak" not in caplog.text and "type=RuntimeError" in caplog.text


# --- token tool --------------------------------------------------------------------------------

def test_token_tool_issues_scopeless_relay_entries(capsys):
    from guest_relay import tokens
    assert tokens.main(["--principal", "lee.claude"]) == 0
    out = capsys.readouterr().out
    entry = json.loads(out[out.index("{"):])
    assert entry["principal"] == "lee.claude" and entry["scopes"] == [] and entry["enabled"] is True
    assert "RELAY token file" in out and "not Compute's" in out
