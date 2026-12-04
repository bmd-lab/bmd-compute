"""Prompt-only enrolment for the BMD Guest relay (GitHub device authorisation).

An agent asks the relay to enrol; the relay obtains a one-time code from
GitHub; the person approves that code once in their browser; the relay checks
that their GitHub account is an active member of the PI-controlled GitHub
organisation and issues a relay
token for ``<github-login>.<agent>``. The token goes back only to the client
that holds the private enrolment secret returned when enrolment started.

Design limits:

- The relay uses a GitHub App owned by the organisation, with only the
  "Members: read" organisation permission and device flow enabled. No client
  secret exists on the VM. The GitHub user token is used for two reads
  (``/user`` and the user's own organisation membership) and then discarded:
  never stored or logged.
- Pending enrolments are held in memory only, bounded in number, expire with
  GitHub's device code (15 minutes by default) and are single-use. Starts are
  rate-limited overall and per client address. Polling faster than GitHub's
  interval is refused without contacting GitHub.
- Issued tokens use BMD Compute's token format, carry no scopes, and are
  written to the relay's own token file. A small registry records who holds
  each enrolled token and when it expires. Manually issued tokens are never
  changed.
- ``revoke`` removes every enrolled token of a GitHub user from the token file
  at once. The relay reads that file on every request, so revocation is
  immediate. Removing someone from the GitHub organisation only stops new enrolments.
  It does not revoke tokens already issued.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from compute_api import auth

GITHUB_WEB = "https://github.com"
GITHUB_API = "https://api.github.com"
REGISTRY_SCHEMA = "bmd_guest_relay.enrolments"
CONFIG_KEYS = {"github_client_id", "github_org", "registry_file", "agents", "token_days",
               "max_pending", "starts_per_minute", "starts_per_address_per_minute"}
# GitHub App client IDs begin "Iv"; OAuth app IDs do not. Only a GitHub App gives the relay user access tokens
# limited to the App's permissions (Organization "Members: read") and to the organisations it is installed on.
_CLIENT_ID = re.compile(r"^Iv[A-Za-z0-9._-]{6,62}$")
_SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_AGENT = re.compile(r"^[a-z][a-z0-9-]{0,19}$")
_LOGIN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
MAX_GITHUB_REPLY = 64 * 1024


class EnrolError(Exception):
    def __init__(self, status_code: int, code: str, message: str, extra: dict | None = None):
        super().__init__(message)
        self.status_code, self.code, self.message, self.extra = status_code, code, message, extra or {}


@dataclass(frozen=True)
class EnrolConfig:
    client_id: str
    org: str
    registry_file: Path
    agents: frozenset
    token_days: int
    max_pending: int
    starts_per_minute: int
    starts_per_address_per_minute: int


def parse_config(document) -> EnrolConfig:
    """Validate the relay configuration's optional "enrolment" object. Raises ValueError."""
    d = document
    if not isinstance(d, dict) or set(d) != CONFIG_KEYS:
        raise ValueError("enrolment keys")
    ints = {"token_days": (1, 90), "max_pending": (1, 100), "starts_per_minute": (1, 120),
            "starts_per_address_per_minute": (1, 30)}
    if (not (isinstance(d["github_client_id"], str) and _CLIENT_ID.fullmatch(d["github_client_id"]))
            or not (isinstance(d["github_org"], str) and _SLUG.fullmatch(d["github_org"]))
            or not (isinstance(d["registry_file"], str) and d["registry_file"].startswith("/") and "\n" not in d["registry_file"])
            or not (isinstance(d["agents"], list) and d["agents"] and len(set(d["agents"])) == len(d["agents"])
                    and all(isinstance(a, str) and _AGENT.fullmatch(a) for a in d["agents"]))
            or not all(type(d[k]) is int and lo <= d[k] <= hi for k, (lo, hi) in ints.items())):
        raise ValueError("enrolment values")
    return EnrolConfig(d["github_client_id"], d["github_org"], Path(d["registry_file"]),
                       frozenset(d["agents"]), d["token_days"], d["max_pending"], d["starts_per_minute"],
                       d["starts_per_address_per_minute"])


# --- GitHub (fixed hosts; no redirects; bounded replies) ------------------------------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect())


def github(method: str, url: str, form: dict | None = None, token: str | None = None) -> tuple[int, dict]:
    headers = {"Accept": "application/json", "User-Agent": "bmd-guest-relay"}
    if token is not None:
        headers.update({"Authorization": "Bearer " + token, "X-GitHub-Api-Version": "2022-11-28"})
    data = urllib.parse.urlencode(form).encode("ascii") if form is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with _OPENER.open(request, timeout=15) as response:
            status, raw = response.status, response.read(MAX_GITHUB_REPLY + 1)
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read(MAX_GITHUB_REPLY + 1)
    except (urllib.error.URLError, OSError):
        raise EnrolError(502, "github_unreachable", "GitHub could not be reached; try again later.") from None
    if len(raw) > MAX_GITHUB_REPLY:
        raise EnrolError(502, "github_error", "Unexpected reply from GitHub.")
    try:
        document = json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        document = {}
    return status, document if isinstance(document, dict) else {}


# --- files: lock, atomic private writes, registry -------------------------------------------------

@contextlib.contextmanager
def locked(registry_file: Path):
    fd = os.open(str(registry_file) + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _write_private(path: Path, document) -> None:
    fd, temporary = tempfile.mkstemp(dir=str(path.parent), prefix="." + path.name + ".")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def load_registry(path: Path) -> dict:
    if not path.exists():
        return {"schema": REGISTRY_SCHEMA, "schema_version": 1, "tokens": {}, "blocked": []}
    document = json.loads(auth._require_safe_location(path).read_text(encoding="utf-8"))
    if (not isinstance(document, dict) or document.get("schema") != REGISTRY_SCHEMA
            or document.get("schema_version") != 1 or not isinstance(document.get("tokens"), dict)
            or not isinstance(document.get("blocked", []), list)):
        raise ValueError("registry")
    return document


def _load_tokens(path: Path) -> dict:
    document = json.loads(auth._require_safe_location(path).read_text(encoding="utf-8"))
    auth._parse_token_document(document)           # raises ApiAuthError if malformed
    return document


def token_expired(config: EnrolConfig, token_id: str, now: float | None = None) -> bool:
    """True only for an enrolled token past its expiry. Manually issued tokens never expire here."""
    try:
        record = load_registry(config.registry_file)["tokens"].get(token_id)
    except (OSError, ValueError, auth.ApiAuthError, json.JSONDecodeError):
        return True                                 # fail closed if the registry is unreadable
    return record is not None and record["expires"] <= (time.time() if now is None else now)


def issue(config: EnrolConfig, tokens_file: Path, github_id: int, login: str, agent: str,
          now: float | None = None) -> tuple[str, str, float]:
    now = time.time() if now is None else now
    principal = f"{login.lower()}.{agent}"
    if not auth.PRINCIPAL_PATTERN.fullmatch(principal):
        raise EnrolError(403, "principal_invalid", "This GitHub account name cannot be used as a relay identity.")
    with locked(config.registry_file):
        registry = load_registry(config.registry_file)
        if any(b.get("github_id") == github_id or b.get("login") == login.lower()
               for b in registry.get("blocked", [])):
            raise EnrolError(403, "not_authorised", "This GitHub account is not authorised for BMD Guest.")
        tokens = _load_tokens(tokens_file)
        enrolled = registry["tokens"]
        if any(e["principal"] == principal and e["token_id"] not in enrolled for e in tokens["principals"]):
            raise EnrolError(409, "principal_conflict", "A manually issued token already uses this identity.")
        drop = {tid for tid, r in enrolled.items() if r["principal"] == principal or r["expires"] <= now}
        token, token_id, verifier = auth.generate_token()
        expires = now + config.token_days * 86400
        enrolled[token_id] = {"principal": principal, "github_id": github_id, "github_login": login,
                              "agent": agent, "issued": now, "expires": expires}
        tokens["principals"] = [e for e in tokens["principals"] if e["token_id"] not in drop]
        tokens["principals"].append({"principal": principal, "token_id": token_id, "verifier": verifier,
                                     "scopes": [], "enabled": True})
        auth._parse_token_document(tokens)
        _write_private(config.registry_file, registry)     # registry first: a crash leaves no unexpiring token
        _write_private(tokens_file, tokens)
        for tid in drop:
            enrolled.pop(tid, None)
        _write_private(config.registry_file, registry)
    return principal, token, expires


def revoke(config: EnrolConfig, tokens_file: Path, login: str | None = None, github_id: int | None = None,
           block: bool = False) -> list[str]:
    """Remove every enrolled token of a GitHub user at once (and optionally block re-enrolment).
    Returns the principals revoked. Manually issued tokens are not touched."""
    with locked(config.registry_file):
        registry = load_registry(config.registry_file)
        match = {tid: r for tid, r in registry["tokens"].items()
                 if (login is not None and r["github_login"].lower() == login.lower())
                 or (github_id is not None and r["github_id"] == github_id)}
        tokens = _load_tokens(tokens_file)
        tokens["principals"] = [e for e in tokens["principals"] if e["token_id"] not in match]
        _write_private(tokens_file, tokens)                # tokens first: revocation takes effect at once
        for tid in match:
            del registry["tokens"][tid]
        if block:                                          # each block pairs a login with its GitHub id where known
            blocked = registry.setdefault("blocked", [])
            pairs = {(r["github_login"].lower(), r["github_id"]) for r in match.values()}
            pairs.add((login.lower() if login is not None else None, github_id))
            for pair_login, pair_id in sorted(pairs, key=str):
                record = {"login": pair_login, "github_id": pair_id}
                if record not in blocked:
                    blocked.append(record)
        _write_private(config.registry_file, registry)
    return sorted({r["principal"] for r in match.values()})


def unblock(config: EnrolConfig, login: str | None = None, github_id: int | None = None) -> None:
    with locked(config.registry_file):
        registry = load_registry(config.registry_file)
        registry["blocked"] = [b for b in registry.get("blocked", [])
                               if not ((login is not None and b.get("login") == login.lower())
                                       or (github_id is not None and b.get("github_id") == github_id))]
        _write_private(config.registry_file, registry)


# --- the two enrolment operations -----------------------------------------------------------------

def _digest(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


@dataclass
class _Pending:
    secret_digest: str
    device_code: str
    agent: str
    interval: int
    expires_at: float
    next_poll: float = 0.0
    busy: bool = False


@dataclass
class Enrolment:
    clock: object = time.monotonic
    pending: dict = field(default_factory=dict)
    starts: deque = field(default_factory=deque)
    starts_by_address: dict = field(default_factory=dict)

    def _purge(self, now: float) -> None:
        for key in [k for k, p in self.pending.items() if p.expires_at <= now]:
            del self.pending[key]
        while self.starts and self.starts[0] <= now - 60:
            self.starts.popleft()
        for address in list(self.starts_by_address):
            recent = [t for t in self.starts_by_address[address] if t > now - 60]
            if recent:
                self.starts_by_address[address] = recent
            else:
                del self.starts_by_address[address]

    async def start(self, config: EnrolConfig, agent, address: str) -> dict:
        if not (isinstance(agent, str) and agent in config.agents):
            raise EnrolError(400, "agent_invalid", "Name your agent as one of: " + ", ".join(sorted(config.agents)) + ".")
        now = self.clock()
        self._purge(now)
        if (len(self.starts) >= config.starts_per_minute
                or len(self.starts_by_address.get(address, [])) >= config.starts_per_address_per_minute):
            raise EnrolError(429, "enrolment_rate_limited", "Too many enrolment requests; wait a minute.")
        if len(self.pending) >= config.max_pending:
            raise EnrolError(503, "enrolment_busy", "Too many enrolments in progress; try again shortly.")
        self.starts.append(now)
        self.starts_by_address.setdefault(address, []).append(now)
        status, reply = await asyncio.to_thread(
            github, "POST", GITHUB_WEB + "/login/device/code", {"client_id": config.client_id})
        try:
            device_code, user_code = str(reply["device_code"]), str(reply["user_code"])
            uri, expires_in, interval = str(reply["verification_uri"]), int(reply["expires_in"]), int(reply["interval"])
        except (KeyError, TypeError, ValueError):
            raise EnrolError(502, "github_error", "GitHub did not start the authorisation.") from None
        if status != 200 or not uri.startswith("https://github.com/") or not 0 < expires_in <= 1800 or not 0 < interval <= 60:
            raise EnrolError(502, "github_error", "GitHub did not start the authorisation.")
        enrolment_id, secret = secrets.token_urlsafe(18), secrets.token_urlsafe(32)
        self.pending[enrolment_id] = _Pending(_digest(secret), device_code, agent, interval, now + expires_in)
        return {"enrolment_id": enrolment_id, "enrolment_secret": secret, "user_code": user_code,
                "verification_uri": uri, "expires_in": expires_in, "interval": interval}

    async def poll(self, config: EnrolConfig, tokens_file: Path, enrolment_id, secret) -> tuple[int, dict]:
        now = self.clock()
        self._purge(now)
        entry = self.pending.get(enrolment_id) if isinstance(enrolment_id, str) else None
        if entry is None or not isinstance(secret, str) or not hmac.compare_digest(_digest(secret), entry.secret_digest):
            raise EnrolError(404, "enrolment_unknown", "No such enrolment, or it has ended; start again.")
        if entry.busy or now < entry.next_poll:
            raise EnrolError(429, "slow_down", "Poll no faster than the interval.",
                             {"retry_after": max(1, int(entry.next_poll - now + 0.999))})
        entry.busy, entry.next_poll = True, now + entry.interval
        try:
            status, reply = await asyncio.to_thread(
                github, "POST", GITHUB_WEB + "/login/oauth/access_token",
                {"client_id": config.client_id, "device_code": entry.device_code,
                 "grant_type": "urn:ietf:params:oauth:grant-type:device_code"})
            error = reply.get("error")
            if error == "authorization_pending":
                return 202, {"status": "pending", "interval": entry.interval}
            if error == "slow_down":
                entry.interval = min(60, entry.interval + 5)
                entry.next_poll = now + entry.interval
                return 202, {"status": "pending", "interval": entry.interval}
            if error == "expired_token":
                self.pending.pop(enrolment_id, None)
                raise EnrolError(410, "enrolment_expired", "The code expired; start again.")
            if error == "access_denied":
                self.pending.pop(enrolment_id, None)
                raise EnrolError(403, "enrolment_denied", "The authorisation was declined on GitHub.")
            github_token = reply.get("access_token")
            if status != 200 or not isinstance(github_token, str) or not github_token:
                raise EnrolError(502, "github_error", "Unexpected reply from GitHub.")
            self.pending.pop(enrolment_id, None)            # single use from here on, whatever happens
            return 200, await asyncio.to_thread(self._finish, config, tokens_file, entry.agent, github_token)
        finally:
            entry.busy = False

    @staticmethod
    def _finish(config: EnrolConfig, tokens_file: Path, agent: str, github_token: str) -> dict:
        status, user = github("GET", GITHUB_API + "/user", token=github_token)
        login, github_id = user.get("login"), user.get("id")
        if status != 200 or not (isinstance(login, str) and _LOGIN.fullmatch(login)) or type(github_id) is not int:
            raise EnrolError(502, "github_error", "GitHub did not identify the account.")
        # The person's own membership; needs only the App's Organization "Members: read" permission.
        url = f"{GITHUB_API}/user/memberships/orgs/{urllib.parse.quote(config.org)}"
        status, membership = github("GET", url, token=github_token)
        del github_token                                    # used for these two reads only; never stored
        if status != 200 or membership.get("state") != "active":
            raise EnrolError(403, "not_authorised",
                             f"GitHub account '{login}' is not an active member of the {config.org} organisation. "
                             "Ask the PI to add it, then enrol again.")
        principal, token, expires = issue(config, tokens_file, github_id, login, agent)
        return {"principal": principal, "token": token, "expires_at": int(expires)}
