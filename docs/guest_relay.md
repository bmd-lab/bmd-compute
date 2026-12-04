# BMD Guest transport relay

Status: **review branch; not deployed.** `ask` stays disabled until the PI
approves conversations through a relay (proposed decision D-027).

The relay lets authorised agents (the Codex app on Windows or macOS, Claude, and
future agents) reach BMD Guest, the lab's scientific agent on POWER, over HTTPS
to this VM. They need no SSH, WSL or POWER account. BMD Guest and its model
stay on POWER, and the relay works with any model.

```
agent ──HTTPS + relay token──▶ guest_relay (VM; separate process, TLS by uvicorn)
        ──ssh, restricted relay key──▶ POWER bmdguest: bmd_guest_session.py --relay --words …
```

## What it is and is not

- **Separate from BMD Compute.** It is its own process and package. It serves
  only `GET /guest/v1/identity` and `POST /guest/v1/{onboard,document,ask}`. It
  imports only `compute_api.auth`, and has no Compute route, planner or
  submission code. Compute's listener on port 8000 is unchanged.
- **One identity per agent.** Each agent has its own token, issued with
  `python -m guest_relay.tokens --principal <person>.<tool>` and kept in the
  relay's own token file (same format as Compute's). Relay tokens carry no
  scopes. A token with any Compute scope is refused, so scientific credentials
  never work here and relay tokens never work on Compute. The token file is
  read on every request, so setting `"enabled": false` revokes a token at once.
- **Transport only.** Request and reply bodies are passed as bytes and never
  parsed, stored, queued, cached or logged. The log line is principal,
  operation, status, byte counts and duration. Unexpected failures log only the
  exception type.
- **Bounded and cleaned up.** Replies are size-checked while they are read
  (4 MiB), so an oversized reply is cut off without being buffered. On a
  timeout, an oversized reply or a cancelled request (for example a client
  disconnect), the relay kills the `ssh` process's whole process group and
  reaps it.
- **One POWER command.** The relay runs `ssh -F none -T` with `BatchMode`,
  `IdentitiesOnly`, no agent and strict host-key checking against its own
  known-hosts file. The remote command is `<word> <principal>`. On POWER the
  relay key's forced command is BMD Guest's session in `--relay` mode, limited
  to the words listed with `--words`.
- **Continuing conversations.** `ask` carries one turn. The agent keeps the
  returned `conversation` and sends it back with its next message, as on the
  SSH channel. Nothing is kept on the VM or on POWER.

## Configuration (`BMD_GUEST_RELAY_CONFIG`, mode 600, outside the checkout)

```json
{
  "tokens_file": "/a/home/cc/enginer/leeburton/.config/bmd-guest-relay/tokens.json",
  "ssh_key": "/a/home/cc/enginer/leeburton/.ssh/bmd_guest_relay",
  "known_hosts": "/a/home/cc/enginer/leeburton/.config/bmd-guest-relay/known_hosts",
  "target": "bmdguest@powerslurm-login.tau.ac.il",
  "words": ["onboard", "document"],
  "max_concurrent": 2,
  "timeout_seconds": 300
}
```

Adding `"ask"` to `words` (and to the POWER key's `--words`) is the switch
for conversations. Both need the PI's decision.

## Running (from the Compute checkout, in Compute's environment)

```bash
BMD_GUEST_RELAY_CONFIG=$HOME/.config/bmd-guest-relay/config.json \
python -m uvicorn guest_relay.app:app --host 0.0.0.0 --port <PORT> \
  --ssl-certfile <fullchain.pem> --ssl-keyfile <private key> \
  --no-access-log --no-server-header --no-proxy-headers --limit-concurrency 16
```

`--no-access-log` keeps uvicorn's own request log off. The relay writes its
metadata-only line through the `guest_relay` logger.

## Prompt-only enrolment (optional; off unless configured)

Agents can obtain their own relay token without any manual step except one
browser approval by the person. This uses GitHub's device authorisation and
membership of the PI-controlled GitHub organisation `bmd-lab`.

1. `POST /guest/v1/enrol` `{"agent": "codex"}` returns `enrolment_id`,
   `enrolment_secret` (private), `user_code`, `verification_uri`,
   `expires_in` and `interval`.
2. The person opens `verification_uri`, enters `user_code` and approves
   "BMD Guest".
3. `POST /guest/v1/enrol/poll` `{"enrolment_id", "enrolment_secret"}` returns
   202 until approval, then, once only, 200
   `{"principal": "<github-login>.<agent>", "token", "expires_at"}`.
   Non-members get 403 `not_authorised`.

**Limits.**
- Pending enrolments are held in memory, bounded by `max_pending`,
  single-use, and expire with GitHub's code (15 minutes).
- Starts are rate-limited overall and per client address.
- Polling faster than `interval` is refused without contacting GitHub.
- Identifiers and secrets are random (18 and 32 bytes).
- The token is returned only to a request carrying the enrolment secret.
- The GitHub user token is used for `/user` and the person's own
  organisation-membership read (`/user/memberships/orgs/bmd-lab`),
  then discarded.
- Logs carry no token, secret or code.

**Tokens.**
- Issued tokens carry no scopes and live in the relay token file.
- `registry_file` records who holds each one and when it expires
  (`token_days`, at most 90).
- Enrolling again replaces that principal's earlier token.
- Manually issued tokens are never changed and do not expire.
- An identity already used by a manual token is refused (409).

**Revocation.**
- `python -m guest_relay.enrol_admin --config CONFIG revoke --login <github-login>`
  removes all of that user's enrolled tokens at once. The relay reads the
  token file on every request, so this takes effect immediately.
- Add `--block` to refuse re-enrolment until `unblock`.
- `list` shows holders and expiry dates, never tokens.
- Removing someone from the GitHub organisation stops **new** enrolments only. It
  does not revoke tokens already issued: use `revoke`.

**GitHub App (once, by an organisation owner).**
- Create a GitHub App owned by `bmd-lab`. Permissions: Organization
  "Members: read-only" only. No repository permissions, no webhook.
- Enable Device Flow.
- Install it on `bmd-lab` only. An app owned by the organisation needs no
  separate OAuth approval.
- Put its client ID in the configuration. It begins `Iv`; the relay refuses
  any other kind, such as an OAuth app's ID. The device flow uses no client
  secret, so none is stored on the VM.

**Configuration** (add to the relay configuration):

```json
"enrolment": {
  "github_client_id": "<GitHub App client ID>",
  "github_org": "bmd-lab",
  "registry_file": "/a/home/cc/enginer/leeburton/.config/bmd-guest-relay/enrolments.json",
  "agents": ["codex", "claude", "cursor", "agent"],
  "token_days": 30,
  "max_pending": 20,
  "starts_per_minute": 10,
  "starts_per_address_per_minute": 3
}
```

**Before enabling.**
- Only with a publicly trusted certificate installed and tested on the
  relay. With a self-signed certificate, clients would need a manual step.
- Run one uvicorn worker: pending enrolments are per process.
- The VM needs outbound HTTPS to `github.com` and `api.github.com`.

## Tests

`pytest tests/test_guest_relay.py tests/test_guest_enrolment.py`. These
tests run without network, ssh or POWER; enrolment is tested against a fake
GitHub server. They also check that the relay module imports nothing from Compute
except `compute_api.auth`.
