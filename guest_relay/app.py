"""BMD Guest transport relay: HTTPS on the BMD VM to BMD Guest's session on POWER.

One authenticated agent's request goes to BMD Guest and Guest's reply goes
back to that agent only. The relay

- serves only ``GET /guest/v1/identity`` and ``POST /guest/v1/{onboard,document,ask}``;
  no BMD Compute route exists here, and it imports nothing from Compute except
  :mod:`compute_api.auth`;
- authenticates every request with a BMD Compute-format bearer token from its
  own token file. Relay tokens carry no scopes; a token with any Compute scope
  is refused, so scientific credentials never work here and relay tokens never
  work on Compute;
- does not interpret, retain, log or redistribute content: bodies are passed
  as bytes to one fixed ``ssh`` command and the reply is returned as bytes;
  nothing is parsed, stored, queued or cached, and logs carry only principal,
  operation, status, byte counts and duration;
- reaches POWER only through a restricted relay key whose forced command is
  BMD Guest's session (``--relay``), with no agent, no forwarding and strict
  host-key checking;
- serves only the operations listed in its configuration. ``ask`` is off
  unless the configuration lists it.

Configuration: JSON named by ``BMD_GUEST_RELAY_CONFIG``, read on every request,
owned by the service user and not readable by others. Everything fails closed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
import time
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from compute_api import auth
from guest_relay import enrolment

CONFIG_ENV = "BMD_GUEST_RELAY_CONFIG"
WORDS = ("onboard", "document", "ask")
MAX_BODY_BYTES = 256 * 1024          # BMD Guest's session reads at most this much
MAX_REPLY_BYTES = 4 * 1024 * 1024
SSH = "/usr/bin/ssh"
SSH_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8"}   # no SSH_AUTH_SOCK, no inherited secrets
CONFIG_KEYS = {"tokens_file", "ssh_key", "known_hosts", "target", "words", "max_concurrent", "timeout_seconds"}
_TARGET = re.compile(r"^[a-z_][a-z0-9_-]{0,31}@[a-z0-9][a-z0-9.-]{0,252}$")
API = "guest-relay-v1"

log = logging.getLogger("guest_relay")


class RelayError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code, self.code, self.message = status_code, code, message


@dataclass(frozen=True)
class Config:
    tokens_file: Path
    ssh_key: str
    known_hosts: str
    target: str
    words: frozenset
    max_concurrent: int
    timeout_seconds: int
    enrolment: object = None            # enrolment.EnrolConfig when prompt-only enrolment is offered


def _not_configured() -> RelayError:
    return RelayError(503, "relay_not_configured", "The BMD Guest relay is not configured.")


def load_config(environ=None) -> Config:
    environ = os.environ if environ is None else environ
    value = str(environ.get(CONFIG_ENV) or "").strip()
    if not value or not value.startswith("/"):
        raise _not_configured()
    try:
        path = auth._require_safe_location(Path(value))   # same rules as Compute's token file
        document = json.loads(path.read_bytes().decode("utf-8"))
    except (auth.ApiAuthError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise _not_configured() from None
    if not isinstance(document, dict) or not CONFIG_KEYS <= set(document) <= CONFIG_KEYS | {"enrolment"}:
        raise _not_configured()
    paths = [document[k] for k in ("tokens_file", "ssh_key", "known_hosts")]
    words = document["words"]
    if (
        not all(isinstance(p, str) and p.startswith("/") and "\n" not in p for p in paths)
        or not (isinstance(document["target"], str) and _TARGET.fullmatch(document["target"]))
        or not (isinstance(words, list) and words and len(set(words)) == len(words) and set(words) <= set(WORDS))
        or not (type(document["max_concurrent"]) is int and 1 <= document["max_concurrent"] <= 8)
        or not (type(document["timeout_seconds"]) is int and 10 <= document["timeout_seconds"] <= 900)
    ):
        raise _not_configured()
    enrol = None
    if "enrolment" in document:                  # absent: enrolment is not offered (the default)
        try:
            enrol = enrolment.parse_config(document["enrolment"])
        except ValueError:
            raise _not_configured() from None
    return Config(Path(document["tokens_file"]), document["ssh_key"], document["known_hosts"], document["target"],
                  frozenset(words), document["max_concurrent"], document["timeout_seconds"], enrol)


def ssh_argv(config: Config, word: str, principal: str) -> list[str]:
    """The only command the relay runs. Nothing in it comes from the request except the
    authenticated principal and a word from a closed list."""

    return [
        SSH, "-F", "none", "-T",
        "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "IdentityAgent=none",
        "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={config.known_hosts}",
        "-o", "GlobalKnownHostsFile=/dev/null", "-o", "ClearAllForwardings=yes", "-o", "ForwardAgent=no",
        "-o", "ForwardX11=no", "-o", "PermitLocalCommand=no", "-o", "RequestTTY=no",
        "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2",
        "-o", "LogLevel=ERROR", "-i", config.ssh_key,
        "--", config.target, f"{word} {principal}",
    ]


async def _spawn(argv: list[str]):
    # start_new_session: the child leads its own process group, so cleanup can end the whole group.
    return await asyncio.create_subprocess_exec(
        *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, env=dict(SSH_ENV), start_new_session=True)


async def _feed(stdin, body: bytes) -> None:
    try:
        stdin.write(body)
        await stdin.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass                                  # the reader side reports what happened
    finally:
        stdin.close()


async def _read_limited(stdout, limit: int) -> bytes:
    """Read the reply in chunks and stop as soon as it exceeds `limit`: never buffers more than limit + 64 KiB."""
    data = bytearray()
    while True:
        chunk = await stdout.read(64 * 1024)
        if not chunk:
            return bytes(data)
        data.extend(chunk)
        if len(data) > limit:
            raise RelayError(502, "reply_too_large", "BMD Guest's reply was too large.")


def _kill_group(process) -> None:
    """SIGKILL the child's whole process group. Only while the child is unreaped, so its
    pid (which is also the group id) cannot have been reused."""
    if process.returncode is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


async def exchange(argv: list[str], body: bytes, timeout: float) -> tuple[int, bytes]:
    """Run the one relay command: send `body`, return (exit status, reply).

    The reply is size-limited while it is read. On every exit other than a normal
    finish (timeout, oversized reply, cancellation such as a client disconnect, or
    any error) the process group is killed and the child reaped before returning."""
    process = await _spawn(argv)
    try:
        async def run() -> bytes:
            feeding = asyncio.ensure_future(_feed(process.stdin, body))
            try:
                reply = await _read_limited(process.stdout, MAX_REPLY_BYTES)
            except BaseException:
                feeding.cancel()
                await asyncio.gather(feeding, return_exceptions=True)
                raise
            await feeding                      # the whole request is always sent before a normal finish
            await process.wait()
            return reply

        try:
            reply = await asyncio.wait_for(run(), timeout=timeout)
        except asyncio.TimeoutError:
            raise RelayError(504, "guest_timeout", "BMD Guest did not answer in time.") from None
        return process.returncode, reply
    finally:
        if process.returncode is None:
            _kill_group(process)
            try:                               # shielded: a second cancellation must not skip reaping
                await asyncio.shield(asyncio.wait_for(process.wait(), timeout=5))
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass


def _error(status_code: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"api_version": API, "error": {"code": code, "message": message}}, status_code=status_code,
                        headers={"Cache-Control": "no-store", **(headers or {})})


def create_app() -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.relay_active = 0          # requests in progress; above the limit the relay refuses, never queues
    app.state.enrolment = enrolment.Enrolment()     # pending enrolments: in memory, bounded, single-use

    def authorize(request: Request) -> tuple[Config, auth.Principal]:
        if request.url.query:
            raise RelayError(400, "query_not_allowed", "Requests must not carry a query string.")
        config = load_config()
        principal = auth.authenticate(request.headers.getlist("authorization"),
                                      environ={auth.TOKENS_FILE_ENV: str(config.tokens_file)})
        if principal.scopes:
            raise RelayError(403, "scientific_token_refused",
                             "BMD Compute tokens are not accepted here; use a BMD Guest relay token.")
        if config.enrolment is not None and enrolment.token_expired(config.enrolment, principal.token_id):
            raise RelayError(401, "token_expired", "This relay token has expired; enrol again.")
        return config, principal

    async def read_body(request: Request, word: str) -> bytes:
        declared = request.headers.get("content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > MAX_BODY_BYTES):
            raise RelayError(413, "request_too_large", "The request body is too large.")
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > MAX_BODY_BYTES:
                raise RelayError(413, "request_too_large", "The request body is too large.")
        if word == "onboard":
            if body:
                raise RelayError(400, "unexpected_body", "onboard takes no request body.")
        else:
            media = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if media != "application/json":
                raise RelayError(415, "unsupported_media_type", "Send the request body as application/json.")
        return bytes(body)

    async def relay(config: Config, word: str, principal: str, body: bytes) -> Response:
        if app.state.relay_active >= config.max_concurrent:
            raise RelayError(503, "relay_busy", "BMD Guest is busy; try again shortly.")
        app.state.relay_active += 1
        try:
            returncode, stdout = await exchange(ssh_argv(config, word, principal), body, config.timeout_seconds)
        except OSError:
            raise RelayError(502, "guest_unreachable", "BMD Guest could not be reached.") from None
        finally:
            app.state.relay_active -= 1
        if returncode not in (0, 1):
            raise RelayError(502, "guest_unreachable", "BMD Guest could not be reached.")
        text_reply = word == "onboard" and returncode == 0
        return Response(stdout, status_code=200 if returncode == 0 else 502,
                        media_type="text/plain; charset=utf-8" if text_reply else "application/json",
                        headers={"Cache-Control": "no-store"})

    async def handle(request: Request, word: str | None) -> Response:
        started, principal, size, response = time.monotonic(), "-", 0, None
        try:
            config, who = authorize(request)
            principal = who.principal
            if word is None:
                response = JSONResponse({"api_version": API, "principal": principal,
                                         "operations": sorted(config.words)}, headers={"Cache-Control": "no-store"})
            else:
                if word not in config.words:
                    raise RelayError(403, "operation_disabled",
                                     f"'{word}' is not enabled on this relay.")
                body = await read_body(request, word)
                size = len(body)
                response = await relay(config, word, principal, body)
        except auth.ApiAuthError as exc:
            headers = {"WWW-Authenticate": 'Bearer realm="bmd-guest-relay"'} if exc.status_code == 401 else None
            response = _error(exc.status_code, exc.code, exc.message, headers)
        except RelayError as exc:
            response = _error(exc.status_code, exc.code, exc.message)
        except Exception as exc:                       # never let a traceback (or content) reach a log or client
            log.error("relay_error type=%s", type(exc).__name__)
            response = _error(500, "relay_error", "The relay failed; nothing was stored.")
        log.info("principal=%s operation=%s status=%d in=%d out=%d ms=%d", principal, word or "identity",
                 response.status_code, size, len(response.body), int((time.monotonic() - started) * 1000))
        return response

    async def enrol_handle(request: Request, operation: str) -> Response:
        """Enrolment never reaches BMD Guest. Logs carry no token, secret or code."""
        started, outcome, response = time.monotonic(), "-", None
        address = request.client.host if request.client is not None else "-"
        try:
            if request.url.query:
                raise RelayError(400, "query_not_allowed", "Requests must not carry a query string.")
            config = load_config()
            if config.enrolment is None:
                raise RelayError(404, "enrolment_disabled", "Enrolment is not offered by this relay.")
            if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
                raise RelayError(415, "unsupported_media_type", "Send the request body as application/json.")
            raw = bytearray()
            async for chunk in request.stream():
                raw.extend(chunk)
                if len(raw) > 4096:
                    raise RelayError(413, "request_too_large", "The request body is too large.")
            try:
                body = json.loads(bytes(raw).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                body = None
            expected = {"agent"} if operation == "start" else {"enrolment_id", "enrolment_secret"}
            if not isinstance(body, dict) or set(body) != expected:
                raise RelayError(400, "invalid_request", "Send exactly: " + ", ".join(sorted(expected)) + ".")
            if operation == "start":
                status, reply = 200, await app.state.enrolment.start(config.enrolment, body["agent"], address)
                outcome = "started agent=" + body["agent"]
            else:
                status, reply = await app.state.enrolment.poll(config.enrolment, config.tokens_file,
                                                               body["enrolment_id"], body["enrolment_secret"])
                outcome = "issued principal=" + reply["principal"] if status == 200 else "pending"
            response = JSONResponse({"api_version": API, **reply}, status_code=status,
                                    headers={"Cache-Control": "no-store"})
        except enrolment.EnrolError as exc:
            retry = exc.extra.get("retry_after")
            response = _error(exc.status_code, exc.code, exc.message,
                              {"Retry-After": str(retry)} if retry else None)
            outcome = exc.code
        except RelayError as exc:
            response = _error(exc.status_code, exc.code, exc.message)
            outcome = exc.code
        except Exception as exc:                       # never let a traceback (or a token) reach a log or client
            log.error("enrol_error type=%s", type(exc).__name__)
            response = _error(500, "relay_error", "Enrolment failed; nothing was issued.")
            outcome = "error"
        log.info("enrol operation=%s status=%d outcome=%s address=%s ms=%d", operation, response.status_code,
                 outcome, address, int((time.monotonic() - started) * 1000))
        return response

    @app.post("/guest/v1/enrol")
    async def enrol_start(request: Request) -> Response:
        return await enrol_handle(request, "start")

    @app.post("/guest/v1/enrol/poll")
    async def enrol_poll(request: Request) -> Response:
        return await enrol_handle(request, "poll")

    @app.get("/guest/v1/identity")
    async def identity(request: Request) -> Response:
        return await handle(request, None)

    @app.post("/guest/v1/{word}")
    async def operation(word: str, request: Request) -> Response:
        if word not in WORDS:
            return _error(404, "not_found", "Unknown operation.")
        return await handle(request, word)

    return app


app = create_app()
