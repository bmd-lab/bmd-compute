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

## Tests

`pytest tests/test_guest_relay.py`. These tests run without network, ssh or
POWER. They also check that the relay module imports nothing from Compute
except `compute_api.auth`.
