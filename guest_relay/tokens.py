"""Generate a BMD Guest relay token and the matching relay token-file entry.

Usage::

    python -m guest_relay.tokens --principal lee.codex

One principal per connecting agent (person and tool, AI_AGENTS.md A2.2). The
token is printed once and stored nowhere. The entry has no scopes: add it to
the relay's own token file (``tokens_file`` in the relay configuration), never
to BMD Compute's token file. The relay refuses any token that carries a Compute
scope.
"""

from __future__ import annotations

import argparse
import json
import sys

from compute_api.auth import PRINCIPAL_PATTERN, TOKENS_FILE_SCHEMA, TOKENS_FILE_SCHEMA_VERSION, generate_token


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m guest_relay.tokens")
    parser.add_argument("--principal", required=True, help="one per agent, for example lee.codex or lee.claude")
    args = parser.parse_args(argv)
    if not PRINCIPAL_PATTERN.fullmatch(args.principal):
        parser.error("principal must match ^[a-z0-9][a-z0-9._-]{0,63}$")
    token, token_id, verifier = generate_token()
    entry = {"principal": args.principal, "token_id": token_id, "verifier": verifier, "scopes": [], "enabled": True}
    sys.stdout.write("Relay token (shown once; give it privately to the agent's owner):\n")
    sys.stdout.write(f"{token}\n\n")
    sys.stdout.write(f"Add this entry to the 'principals' list of the RELAY token file "
                     f"(schema {TOKENS_FILE_SCHEMA} v{TOKENS_FILE_SCHEMA_VERSION}), not Compute's:\n")
    sys.stdout.write(json.dumps(entry, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
