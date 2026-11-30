"""The BMD Compute citation registry (``citations.json``) and its lock (``citations.lock.json``).

Three parts, kept separate:

* ``references``: bibliographic entries. ``verified`` entries were checked once, when added, and are
  the only ones ever rendered as references. ``pending`` entries carry a label and a DOI candidate for
  ``tools/verify_citations.py``; a Methods text that needs one says that its reference is pending.
* ``software``: version-specific citation guidance, as the software states it for a release range.
  Historical ranges are kept. A recorded version outside every range is reported as unmapped, never
  matched to the nearest range.
* ``methods``: method-dependent references (functional, PAW, dispersion, DFT+U, smearing, band paths).

Selection is offline and deterministic. The lock holds a SHA-256 of every verified entry and of each
software's guidance, so a verified entry cannot change without being verified again.
"""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

REGISTRY_PATH = Path(__file__).with_name("citations.json")
LOCK_PATH = Path(__file__).with_name("citations.lock.json")
REGISTRY_SCHEMA = "bmd_compute.citation_registry"
LOCK_SCHEMA = "bmd_compute.citation_lock"
REFERENCE_STATUSES = ("verified", "pending")
VERIFIED_FIELDS = ("type", "authors", "title", "journal", "year", "verified")


class RegistryError(ValueError):
    pass


def fingerprint(value: Any) -> str:
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def lock_payload(registry: dict) -> dict:
    """The lock content that matches ``registry``: fingerprints of what has been verified."""

    return {
        "schema": LOCK_SCHEMA,
        "schema_version": 1,
        "references": {
            key: fingerprint(entry)
            for key, entry in sorted(registry["references"].items())
            if entry.get("status") == "verified"
        },
        "software": {name: fingerprint(entry) for name, entry in sorted(registry["software"].items())},
        "methods": fingerprint(registry["methods"]),
    }


def registry_problems(registry: dict, lock: dict | None) -> list[str]:
    """Structural problems of a registry, and every difference from its lock."""

    problems = []
    if registry.get("schema") != REGISTRY_SCHEMA:
        problems.append("not a citation registry")
        return problems
    references = registry.get("references") or {}
    for key, entry in references.items():
        status = entry.get("status")
        if status not in REFERENCE_STATUSES:
            problems.append(f"{key}: unknown status {status!r}")
        elif status == "verified":
            missing = [field for field in VERIFIED_FIELDS if not entry.get(field)]
            if missing:
                problems.append(f"{key}: verified entry lacks {', '.join(missing)}")
            if not entry.get("doi") and not entry.get("eprint"):
                problems.append(f"{key}: verified entry has no DOI or eprint")
        elif "doi" in entry or not entry.get("label"):
            problems.append(f"{key}: a pending entry has a label and a doi_candidate only")
    cited = [
        (f"software {name}", key)
        for name, software in (registry.get("software") or {}).items()
        for rule in software.get("guidance") or []
        for key in rule.get("cite") or []
    ] + [
        (f"method {name}", key)
        for name, method in (registry.get("methods") or {}).items()
        for key in method.get("cite") or []
    ]
    problems += [f"{owner} cites unknown reference {key}" for owner, key in cited if key not in references]
    for name, method in (registry.get("methods") or {}).items():
        if not method.get("cite") and not method.get("note"):
            problems.append(f"method {name}: no reference and no note saying why")
    for name, software in (registry.get("software") or {}).items():
        for rule in software.get("guidance") or []:
            versions = rule.get("versions") or {}
            if not versions.get("any") and parse_version(versions.get("min")) is None:
                problems.append(f"software {name}: a guidance range without a minimum version")
            for key in rule.get("cite") or []:
                if references.get(key, {}).get("status") != "verified":
                    problems.append(f"software {name}: guidance cites unverified reference {key}")
    if lock is None:
        problems.append("citations.lock.json is missing")
        return problems
    expected = lock_payload(registry)
    for part in ("references", "software"):
        locked, current = lock.get(part) or {}, expected[part]
        for key in sorted(set(locked) | set(current)):
            if locked.get(key) != current.get(key):
                problems.append(f"{part} {key}: differs from citations.lock.json (verify it again)")
    if lock.get("methods") != expected["methods"]:
        problems.append("methods: differ from citations.lock.json (verify them again)")
    return problems


@lru_cache(maxsize=1)
def load_registry() -> dict:
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8")) if LOCK_PATH.is_file() else None
    problems = registry_problems(registry, lock)
    if problems:
        raise RegistryError("; ".join(problems))
    return registry


def parse_version(text: Any) -> tuple[int, ...] | None:
    """``"4.8.1"`` -> ``(4, 8, 1)``; anything that is not a plain dotted release is None."""

    match = re.fullmatch(r"\s*v?(\d+(?:\.\d+)*)\s*", str(text or ""))
    return tuple(int(part) for part in match.group(1).split(".")) if match else None


def _padded(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    width = max(len(a), len(b))
    return a + (0,) * (width - len(a)), b + (0,) * (width - len(b))


def version_in_range(version: str | None, versions: dict) -> bool:
    if versions.get("any"):
        return True
    parsed = parse_version(version)
    if parsed is None:
        return False
    for bound, accept in (("min", lambda v, b: v >= b), ("max", lambda v, b: v <= b), ("below", lambda v, b: v < b)):
        if bound in versions:
            limit = parse_version(versions[bound])
            if limit is None or not accept(*_padded(parsed, limit)):
                return False
    return True


def software_guidance(name: str, version: str | None, registry: dict | None = None) -> dict:
    """The citation guidance for ``name`` at its recorded ``version``.

    ``{"status": "mapped", "cite": [...], "source": ...}``, or ``"unmapped"`` (a recorded version with
    no verified guidance) or ``"unrecorded"`` (no version recorded and the guidance is version specific).
    """

    registry = registry or load_registry()
    software = registry["software"].get(name)
    if software is None:
        return {"status": "unknown", "cite": []}
    rules = software.get("guidance") or []
    universal = [rule for rule in rules if (rule.get("versions") or {}).get("any")]
    if not version and not universal:
        return {"status": "unrecorded", "cite": []}
    for rule in rules:
        if version_in_range(version, rule.get("versions") or {}):
            return {"status": "mapped", "cite": list(rule.get("cite") or []), "source": rule.get("source")}
    return {"status": "unmapped", "cite": []}


def method_references(name: str, registry: dict | None = None) -> dict:
    registry = registry or load_registry()
    method = registry["methods"].get(name)
    if method is None:
        raise KeyError(name)
    return method
