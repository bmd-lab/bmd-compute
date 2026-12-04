"""Tests for prompt-only enrolment (guest_relay/enrolment.py) against a fake GitHub.

The fake GitHub is a real local HTTP server implementing the four endpoints
the relay uses: device code, token polling, /user and team membership.
No network, no ssh, no POWER.
"""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from starlette.testclient import TestClient

from compute_api import auth
from guest_relay import app as relay
from guest_relay import enrol_admin, enrolment

CLIENT_ID = "Iv23liFAKEclient"


class FakeGitHub:
    """State the tests control: which device codes are approved, by whom, and team members."""

    def __init__(self):
        self.users = {"tok-alice": ("alice", 101), "tok-bob": ("Bob-Smith", 202), "tok-eve": ("eve", 303)}
        self.team = {"alice", "Bob-Smith"}
        self.device = {}          # device_code -> state: pending | denied | expired | <user token>
        self.calls = []
        self.counter = 0
        self.lock = threading.Lock()

    def approve(self, device_code, user_token):
        self.device[device_code] = user_token

    def handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, document):
                raw = json.dumps(document).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                form = {k: v[0] for k, v in parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode()).items()}
                with fake.lock:
                    fake.calls.append((self.path, form, None))
                    if self.path == "/login/device/code":
                        assert form == {"client_id": CLIENT_ID}, form          # no scope, no secret
                        fake.counter += 1
                        code = f"dev-{fake.counter}"
                        fake.device[code] = "pending"
                        return self.reply(200, {"device_code": code, "user_code": f"ABCD-{fake.counter:04d}",
                                                "verification_uri": "https://github.com/login/device",
                                                "expires_in": 900, "interval": 5})
                    if self.path == "/login/oauth/access_token":
                        assert set(form) == {"client_id", "device_code", "grant_type"}, form
                        assert form["grant_type"] == "urn:ietf:params:oauth:grant-type:device_code"
                        state = fake.device.get(form["device_code"], "expired")
                        if state in ("pending", "slow_down"):
                            return self.reply(200, {"error": "authorization_pending" if state == "pending" else "slow_down"})
                        if state == "denied":
                            return self.reply(200, {"error": "access_denied"})
                        if state == "expired":
                            return self.reply(200, {"error": "expired_token"})
                        fake.device[form["device_code"]] = "expired"           # a device code yields one token
                        return self.reply(200, {"access_token": state, "token_type": "bearer"})
                self.reply(404, {})

            def do_GET(self):
                token = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
                with fake.lock:
                    fake.calls.append((self.path, None, token))
                    user = fake.users.get(token)
                    if user is None:
                        return self.reply(401, {})
                    if self.path == "/user":
                        return self.reply(200, {"login": user[0], "id": user[1]})
                    prefix = "/orgs/bmd-lab/teams/bmd-guest/memberships/"
                    if self.path.startswith(prefix):
                        member = self.path[len(prefix):]
                        if member == user[0] and member in fake.team:
                            return self.reply(200, {"state": "active", "role": "member"})
                        return self.reply(404, {"message": "Not Found"})
                self.reply(404, {})

        return Handler


@pytest.fixture
def github(monkeypatch):
    fake = FakeGitHub()
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(enrolment, "GITHUB_WEB", base)
    monkeypatch.setattr(enrolment, "GITHUB_API", base)
    yield fake
    server.shutdown()


def _private(path: Path, document) -> Path:
    path.write_text(json.dumps(document))
    path.chmod(0o600)
    return path


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def env(tmp_path, monkeypatch, github):
    manual_token, manual_token_id, manual_verifier = auth.generate_token()
    tokens = _private(tmp_path / "relay_tokens.json", {
        "schema": auth.TOKENS_FILE_SCHEMA, "schema_version": auth.TOKENS_FILE_SCHEMA_VERSION,
        "principals": [{"principal": "lee.codex", "token_id": manual_token_id, "verifier": manual_verifier,
                        "scopes": [], "enabled": True}]})
    config = {"tokens_file": str(tokens), "ssh_key": "/home/svc/.ssh/relay", "known_hosts": "/home/svc/.ssh/kh",
              "target": "bmdguest@power.example", "words": ["onboard", "document", "ask"], "max_concurrent": 2,
              "timeout_seconds": 30,
              "enrolment": {"github_client_id": CLIENT_ID, "github_org": "bmd-lab", "github_team": "bmd-guest",
                            "registry_file": str(tmp_path / "enrolments.json"),
                            "agents": ["codex", "claude", "agent"], "token_days": 30, "max_pending": 3,
                            "starts_per_minute": 10, "starts_per_address_per_minute": 4}}
    path = _private(tmp_path / "relay.json", config)
    monkeypatch.setenv(relay.CONFIG_ENV, str(path))
    app = relay.create_app()
    clock = Clock()
    app.state.enrolment.clock = clock

    def set_config(**changes):
        _private(path, {**config, **changes})

    def set_enrolment(**changes):
        _private(path, {**config, "enrolment": {**config["enrolment"], **changes}})

    return {"client": TestClient(app), "app": app, "clock": clock, "tokens": tokens, "config_path": str(path),
            "registry": tmp_path / "enrolments.json", "manual": manual_token, "set_config": set_config,
            "set_enrolment": set_enrolment}


def start(env, agent="codex"):
    return env["client"].post("/guest/v1/enrol", json={"agent": agent})


def poll(env, started, secret=None):
    body = {"enrolment_id": started["enrolment_id"], "enrolment_secret": secret or started["enrolment_secret"]}
    return env["client"].post("/guest/v1/enrol/poll", json=body)


def enrol(env, github, user_token="tok-alice", agent="codex"):
    started = start(env, agent).json()
    github.approve(f"dev-{github.counter}", user_token)
    reply = poll(env, started)
    env["clock"].now += 6
    return reply


def identity(env, token):
    return env["client"].get("/guest/v1/identity", headers={"Authorization": f"Bearer {token}"})


# --- the whole flow ---------------------------------------------------------------------------------

def test_prompt_only_enrolment_issues_a_working_relay_token(env, github):
    reply = start(env)
    assert reply.status_code == 200
    started = reply.json()
    assert started["verification_uri"] == "https://github.com/login/device"
    assert started["user_code"] == "ABCD-0001" and started["interval"] == 5 and started["expires_in"] == 900
    assert poll(env, started).status_code == 202                           # not yet approved
    github.approve("dev-1", "tok-alice")
    env["clock"].now += 5
    issued = poll(env, started)
    assert issued.status_code == 200
    body = issued.json()
    assert body["principal"] == "alice.codex" and body["token"].startswith("bmdc1.")
    who = identity(env, body["token"])
    assert who.status_code == 200 and who.json()["principal"] == "alice.codex"
    assert identity(env, env["manual"]).json()["principal"] == "lee.codex"   # manual tokens untouched
    entries = json.loads(env["tokens"].read_text())["principals"]
    assert [e["principal"] for e in entries] == ["lee.codex", "alice.codex"]
    assert entries[1]["scopes"] == []


def test_token_is_returned_once_and_only_with_the_enrolment_secret(env, github):
    started = start(env).json()
    github.approve("dev-1", "tok-alice")
    wrong = poll(env, started, secret="x" * 43)
    assert wrong.status_code == 404 and wrong.json()["error"]["code"] == "enrolment_unknown"
    assert not any(path == "/login/oauth/access_token" for path, _, _ in github.calls)   # GitHub not asked
    assert poll(env, started).status_code == 200
    env["clock"].now += 10
    again = poll(env, started)
    assert again.status_code == 404                                       # single use


def test_identifiers_and_secrets_are_unpredictable(env, github):
    first, second = start(env).json(), start(env).json()
    assert first["enrolment_id"] != second["enrolment_id"]
    assert first["enrolment_secret"] != second["enrolment_secret"]
    assert len(first["enrolment_id"]) >= 24 and len(first["enrolment_secret"]) >= 43


def test_device_flow_uses_the_client_id_only(env, github):
    start(env)
    path, form, _ = github.calls[0]
    assert path == "/login/device/code" and form == {"client_id": CLIENT_ID}


# --- authorisation by the PI-controlled team -------------------------------------------------------

def test_non_members_are_refused_and_nothing_is_issued(env, github):
    before = env["tokens"].read_text()
    reply = enrol(env, github, "tok-eve")
    assert reply.status_code == 403 and reply.json()["error"]["code"] == "not_authorised"
    assert env["tokens"].read_text() == before


def test_github_login_becomes_a_lower_case_principal_per_agent(env, github):
    assert enrol(env, github, "tok-bob", "claude").json()["principal"] == "bob-smith.claude"
    assert enrol(env, github, "tok-bob", "codex").json()["principal"] == "bob-smith.codex"


def test_denied_and_expired_codes(env, github):
    started = start(env).json()
    github.device["dev-1"] = "denied"
    assert poll(env, started).json()["error"]["code"] == "enrolment_denied"
    started = start(env).json()
    github.device["dev-2"] = "expired"
    env["clock"].now += 6
    assert poll(env, started).status_code == 410


def test_unknown_agent_and_malformed_requests(env, github):
    assert start(env, "chatbot").json()["error"]["code"] == "agent_invalid"
    client = env["client"]
    assert client.post("/guest/v1/enrol", json={"agent": "codex", "x": 1}).status_code == 400
    assert client.post("/guest/v1/enrol", content=b"agent=codex",
                       headers={"Content-Type": "application/x-www-form-urlencoded"}).status_code == 415
    assert client.post("/guest/v1/enrol", content=b"{" * 5000,
                       headers={"Content-Type": "application/json"}).status_code == 413
    assert client.post("/guest/v1/enrol?x=1", json={"agent": "codex"}).status_code == 400


# --- abuse limits ------------------------------------------------------------------------------------

def test_polling_faster_than_the_interval_does_not_reach_github(env, github):
    started = start(env).json()
    assert poll(env, started).status_code == 202
    calls = len(github.calls)
    fast = poll(env, started)
    assert fast.status_code == 429 and fast.json()["error"]["code"] == "slow_down"
    assert int(fast.headers["Retry-After"]) >= 1 and len(github.calls) == calls


def test_github_slow_down_lengthens_the_interval(env, github):
    started = start(env).json()
    github.device["dev-1"] = "slow_down"
    assert poll(env, started).json()["interval"] == 10


def test_pending_enrolments_are_bounded(env, github):
    for _ in range(3):
        assert start(env).status_code == 200
    reply = start(env)
    assert reply.status_code == 503 and reply.json()["error"]["code"] == "enrolment_busy"
    env["clock"].now += 901                                                # pending codes expire
    assert start(env).status_code == 200


def test_starts_are_rate_limited(env, github):
    env["set_enrolment"](max_pending=50, starts_per_address_per_minute=2)
    assert start(env).status_code == 200 and start(env).status_code == 200
    reply = start(env)
    assert reply.status_code == 429 and reply.json()["error"]["code"] == "enrolment_rate_limited"
    env["clock"].now += 61
    assert start(env).status_code == 200


def test_github_unreachable_is_reported(env, github, monkeypatch):
    monkeypatch.setattr(enrolment, "GITHUB_WEB", "http://127.0.0.1:9")
    assert start(env).json()["error"]["code"] == "github_unreachable"


# --- tokens: replacement, conflicts, expiry, immediate revocation ------------------------------------

def test_enrolling_again_replaces_the_earlier_token(env, github):
    first = enrol(env, github).json()["token"]
    second = enrol(env, github).json()["token"]
    assert identity(env, first).status_code == 401
    assert identity(env, second).status_code == 200


def test_manual_token_identities_are_never_replaced(env, github, monkeypatch):
    github.users["tok-lee"] = ("lee", 404)
    github.team.add("lee")
    reply = enrol(env, github, "tok-lee", "codex")
    assert reply.status_code == 409 and reply.json()["error"]["code"] == "principal_conflict"
    assert identity(env, env["manual"]).status_code == 200


def test_enrolled_tokens_expire(env, github):
    token = enrol(env, github).json()["token"]
    registry = json.loads(env["registry"].read_text())
    for record in registry["tokens"].values():
        record["expires"] = 1.0
    _private(env["registry"], registry)
    reply = identity(env, token)
    assert reply.status_code == 401 and reply.json()["error"]["code"] == "token_expired"
    assert identity(env, env["manual"]).status_code == 200                   # manual tokens do not expire here


def test_admin_revocation_is_immediate_for_all_agents_of_a_user(env, github, capsys):
    codex = enrol(env, github, "tok-alice", "codex").json()["token"]
    claude = enrol(env, github, "tok-alice", "claude").json()["token"]
    bob = enrol(env, github, "tok-bob", "codex").json()["token"]
    assert enrol_admin.main(["--config", env["config_path"], "revoke", "--login", "ALICE"]) == 0
    assert "alice.claude, alice.codex" in capsys.readouterr().out
    assert identity(env, codex).status_code == 401 and identity(env, claude).status_code == 401
    assert identity(env, bob).status_code == 200 and identity(env, env["manual"]).status_code == 200
    assert enrol(env, github).status_code == 200                           # team member, not blocked: may re-enrol


def test_block_prevents_re_enrolment_until_unblocked(env, github, capsys):
    enrol(env, github)
    enrol_admin.main(["--config", env["config_path"], "revoke", "--login", "alice", "--block"])
    reply = enrol(env, github)
    assert reply.status_code == 403 and reply.json()["error"]["code"] == "not_authorised"
    enrol_admin.main(["--config", env["config_path"], "unblock", "--login", "alice"])
    assert enrol(env, github).status_code == 200


def test_admin_list_shows_no_credentials(env, github, capsys):
    token = enrol(env, github).json()["token"]
    enrol_admin.main(["--config", env["config_path"], "list"])
    out = capsys.readouterr().out
    assert "alice.codex" in out and "github=alice (101)" in out and token not in out and "bmdc1." not in out


def test_team_removal_alone_does_not_revoke(env, github):
    """Removing someone from the team stops new enrolments only; revocation is the admin command."""
    token = enrol(env, github).json()["token"]
    github.team.discard("alice")
    assert identity(env, token).status_code == 200
    assert enrol(env, github).json()["error"]["code"] == "not_authorised"


# --- nothing secret is stored or logged ---------------------------------------------------------------

def test_github_tokens_codes_and_secrets_are_never_stored_or_logged(env, github, caplog):
    caplog.set_level(logging.INFO, logger="guest_relay")
    started = start(env).json()
    github.approve("dev-1", "tok-alice")
    token = poll(env, started).json()["token"]
    stored = env["tokens"].read_text() + env["registry"].read_text()
    for secret in ("tok-alice", "dev-1", started["enrolment_secret"], started["user_code"], token):
        assert secret not in stored
        assert secret not in caplog.text
    assert "issued principal=alice.codex" in caplog.text


# --- off unless configured; existing operations unchanged ---------------------------------------------

def test_enrolment_is_off_unless_configured(env, github):
    config = json.loads(Path(env["config_path"]).read_text())
    del config["enrolment"]
    _private(Path(env["config_path"]), config)
    reply = start(env)
    assert reply.status_code == 404 and reply.json()["error"]["code"] == "enrolment_disabled"
    assert identity(env, env["manual"]).status_code == 200
    assert github.calls == []


def test_membership_is_checked_with_the_user_token_against_the_configured_team(env, github):
    enrol(env, github)
    reads = [(path, token) for path, form, token in github.calls if form is None]
    assert reads == [("/user", "tok-alice"), ("/orgs/bmd-lab/teams/bmd-guest/memberships/alice", "tok-alice")]


def test_inactive_membership_is_refused(env, github, monkeypatch):
    original = github.handler

    def pending_handler():
        handler = original()

        class Pending(handler):
            def reply(self, status, document):
                if document.get("state") == "active":
                    document = {**document, "state": "pending"}     # invited but not yet accepted
                super().reply(status, document)
        return Pending
    github.handler = pending_handler
    server = __import__("http.server").server.ThreadingHTTPServer(("127.0.0.1", 0), github.handler())
    __import__("threading").Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(enrolment, "GITHUB_WEB", base)
    monkeypatch.setattr(enrolment, "GITHUB_API", base)
    reply = enrol(env, github)
    server.shutdown()
    assert reply.status_code == 403 and reply.json()["error"]["code"] == "not_authorised"


@pytest.mark.parametrize("change", [{"github_team": "a/b"}, {"github_client_id": "Ov23liOAuthAppId"},
                                    {"github_client_id": "0123456789abcdef0123"}, {"token_days": 0}, {"token_days": 91},
                                    {"agents": []}, {"registry_file": "relative"}, {"extra": 1}])
def test_bad_enrolment_configuration_refuses_everything(env, github, change):
    env["set_enrolment"](**change)
    assert identity(env, env["manual"]).status_code == 503
