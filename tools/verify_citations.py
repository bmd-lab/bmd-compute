"""Check and extend the Methods citation registry (``publication_methods/citations.json``).

Run from the repository root:

    python tools/verify_citations.py check          # offline: registry structure, lock, and version ranges
                                                    # that must cover constraints/scientific-runtime.txt
    python tools/verify_citations.py lookup KEY     # show Crossref's record for KEY's DOI (network)
    python tools/verify_citations.py accept KEY     # pending KEY -> verified from Crossref, update the lock
    python tools/verify_citations.py lock           # rewrite the lock after a reviewed manual edit

``accept`` replaces a pending entry with the bibliographic fields Crossref returns for its DOI
candidate, after you have compared them with the publisher's page. Software guidance (which paper a
release asks to be cited) cannot be looked up this way: read it in that release, edit the
``software`` section by hand, then run ``lock``. The application itself never contacts Crossref.
"""

from __future__ import annotations

import datetime
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from publication_methods.registry import (  # noqa: E402
    LOCK_PATH, REGISTRY_PATH, lock_payload, method_applies, registry_problems,
)

CROSSREF = "https://api.crossref.org/works/"


def _load() -> tuple[dict, dict | None]:
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8")) if LOCK_PATH.is_file() else None
    return registry, lock


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def pinned_versions() -> dict[str, str]:
    """``name==version`` lines of constraints/scientific-runtime.txt."""

    path = ROOT / "constraints" / "scientific-runtime.txt"
    return dict(
        line.strip().split("==", 1)
        for line in path.read_text(encoding="utf-8").splitlines()
        if "==" in line and not line.lstrip().startswith("#")
    )


def pin_problems(registry: dict, pins: dict[str, str]) -> list[str]:
    """Method rules whose verified ``applies`` range does not cover the pinned runtime."""

    problems = []
    for name, method in sorted((registry.get("methods") or {}).items()):
        if "applies" not in method:
            continue
        status = method_applies(name, pins, registry)
        if status["status"] != "mapped":
            pinned = ", ".join(f"{k} {v}" for k, v in sorted((status.get("versions") or {}).items()))
            missing = ", ".join(status.get("missing") or [])
            problems.append(
                f"method {name}: no verified range covers the pinned "
                f"{pinned or 'runtime (missing ' + missing + ')'}; re-read its source at that release, "
                "widen 'applies', then run lock")
    return problems


def crossref(doi: str) -> dict:
    request = urllib.request.Request(
        CROSSREF + urllib.parse.quote(doi), headers={"User-Agent": "bmd-compute-verify-citations"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["message"]


def entry_from_crossref(message: dict, doi: str) -> dict:
    def initials(given: str) -> str:
        parts = given.replace("-", " - ").split()
        return " ".join(p if p == "-" else p[0] + "." for p in parts).replace(" - ", "-")

    year = (message.get("issued") or {}).get("date-parts", [[None]])[0][0]
    journal = (message.get("short-container-title") or message.get("container-title") or [None])[0]
    entry = {
        "status": "verified",
        "type": "article",
        "authors": [[a["family"], initials(a.get("given", ""))] for a in message.get("author", []) if "family" in a],
        "title": " ".join((message.get("title") or [""])[0].split()),
        "journal": journal,
        "volume": message.get("volume"),
        "issue": message.get("issue"),
        "pages": (message.get("page") or message.get("article-number") or "").replace("-", "–") or None,
        "year": year,
        "doi": message.get("DOI") or doi,
        "verified": {"source": CROSSREF + doi, "date": datetime.date.today().isoformat()},
    }
    return {key: value for key, value in entry.items() if value not in (None, "")}


def main(argv: list[str]) -> int:
    command = argv[0] if argv else "check"
    registry, lock = _load()
    if command == "check":
        problems = registry_problems(registry, lock) + pin_problems(registry, pinned_versions())
        pending = sorted(k for k, v in registry["references"].items() if v.get("status") == "pending")
        for problem in problems:
            print("PROBLEM", problem)
        for key in pending:
            print("PENDING", key, "-", registry["references"][key]["label"])
        print("ok" if not problems else "registry has problems")
        return 1 if problems else 0
    if command == "lock":
        _write(LOCK_PATH, lock_payload(registry))
        print("lock written")
        return 0
    if command in ("lookup", "accept") and len(argv) == 2:
        key = argv[1]
        entry = registry["references"][key]
        doi = entry.get("doi") or entry.get("doi_candidate")
        candidate = entry_from_crossref(crossref(doi), doi)
        print(json.dumps(candidate, indent=1, ensure_ascii=False))
        if command == "lookup":
            if entry.get("status") == "verified":
                for field in ("title", "journal", "volume", "pages", "year", "doi"):
                    if str(entry.get(field, "")).lower() != str(candidate.get(field, "")).lower():
                        print(f"DIFFERS {field}: registry {entry.get(field)!r}, Crossref {candidate.get(field)!r}")
            return 0
        if entry.get("status") != "pending":
            print(f"{key} is already verified")
            return 1
        registry["references"][key] = candidate
        problems = [p for p in registry_problems(registry, lock_payload(registry))]
        if problems:
            print("not accepted:", "; ".join(problems))
            return 1
        _write(REGISTRY_PATH, registry)
        _write(LOCK_PATH, lock_payload(registry))
        print(f"{key} verified; lock updated. Review the diff before committing.")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
