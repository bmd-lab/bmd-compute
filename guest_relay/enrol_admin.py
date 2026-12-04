"""Administer enrolled BMD Guest relay tokens (run on the VM by the relay's owner).

    python -m guest_relay.enrol_admin --config CONFIG list
    python -m guest_relay.enrol_admin --config CONFIG revoke --login <github-login> [--block]
    python -m guest_relay.enrol_admin --config CONFIG revoke --github-id <id> [--block]
    python -m guest_relay.enrol_admin --config CONFIG unblock --login <github-login>

`revoke` removes every enrolled relay token of that GitHub user (all agents)
from the relay's token file. The relay reads that file on every request, so
the tokens stop working at once. `--block` also refuses future enrolments by
that account until `unblock`. Removing someone from the GitHub organisation only stops
new enrolments; use `revoke` to end existing access. Manually issued tokens
are managed in the token file as before. Nothing printed here is a credential.
"""

from __future__ import annotations

import argparse
import datetime
import sys

from guest_relay import app as relay
from guest_relay import enrolment


def _config(path: str):
    config = relay.load_config({relay.CONFIG_ENV: path})
    if config.enrolment is None:
        raise SystemExit("enrolment is not configured in " + path)
    return config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m guest_relay.enrol_admin")
    parser.add_argument("--config", required=True, help="the relay configuration file")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    for name in ("revoke", "unblock"):
        sub = commands.add_parser(name)
        who = sub.add_mutually_exclusive_group(required=True)
        who.add_argument("--login")
        who.add_argument("--github-id", type=int)
        if name == "revoke":
            sub.add_argument("--block", action="store_true", help="also refuse future enrolments")
    args = parser.parse_args(argv)
    config = _config(args.config)
    if args.command == "list":
        registry = enrolment.load_registry(config.enrolment.registry_file)
        for record in sorted(registry["tokens"].values(), key=lambda r: r["principal"]):
            expires = datetime.datetime.fromtimestamp(record["expires"], datetime.timezone.utc).date().isoformat()
            print(f'{record["principal"]}\tgithub={record["github_login"]} ({record["github_id"]})\texpires={expires}')
        for record in registry.get("blocked", []):
            print(f'blocked\tgithub={record.get("login")} ({record.get("github_id")})')
        return 0
    if args.command == "revoke":
        revoked = enrolment.revoke(config.enrolment, config.tokens_file, login=args.login,
                                   github_id=args.github_id, block=args.block)
        print("revoked: " + (", ".join(revoked) if revoked else "(no enrolled tokens)")
              + ("; future enrolment blocked" if args.block else ""))
        return 0
    enrolment.unblock(config.enrolment, login=args.login, github_id=args.github_id)
    print("unblocked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
