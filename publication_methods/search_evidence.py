"""Read-only evidence of one completed structure search, for its Methods section.

Runs on POWER as part of one remote command (``context.with_search_methods``), standard library only,
like ``evidence.py``; it prints its result between markers and writes nothing. It reads the search's
step-evidence archive (``<search>/bmd_evidence/steps/<id>/record.json`` and ``INCAR``, written by the
launch bridge for every step it ran) and, if one survives, the ``vasprun.xml`` header of a CalcFold.

What it reports, per ladder step: how many steps were archived, the distinct SHA-256 values of the
executed INCARs with the per-candidate lines the launcher appended removed (so they can be compared
with the frozen plan's ``incar_files``), and how many last relaxations ran with a dispersion correction.
Nothing here interprets the science; the Methods text is built locally from these counts and the plan.
"""

# No ``from __future__`` import: this source is appended to evidence.py in one remote script.

import hashlib as _search_hashlib
import json as _search_json
import os as _search_os
import re as _search_re

SEARCH_EVIDENCE_SCHEMA = "bmd_compute.methods_search_evidence"
SEARCH_EVIDENCE_SCHEMA_VERSION = 1
_SEARCH_MAX_RECORDS = 20000
_SEARCH_MAX_FILE_BYTES = 1024 * 1024
_SEARCH_VASPRUN_HEAD_BYTES = 256 * 1024
_SEARCH_VERSION = _search_re.compile(rb'<i\s+type="string"\s+name="version">\s*([^<\s]+)\s*</i>')


def _search_read(path, limit=_SEARCH_MAX_FILE_BYTES):
    try:
        if _search_os.path.islink(path) or not _search_os.path.isfile(path):
            return None
        with open(path, "rb") as handle:
            data = handle.read(limit + 1)
    except OSError:
        return None
    return data if len(data) <= limit else None


def _search_executed_incar_sha256(incar, appended):
    """SHA-256 of the INCAR as the plan wrote it: the launcher's appended lines removed from the end."""

    # The launcher writes each appended line with a final newline, after the plan's text
    # (bridge/launcher.py complete_candidate_incar and the dispersion line before it).
    text = incar.decode("utf-8", errors="replace")
    tail = appended + "\n" if appended else ""
    if tail and text.endswith(tail):
        text = text[: len(text) - len(tail)]
    return _search_hashlib.sha256(text.encode("utf-8")).hexdigest()


def _search_vasp_version(search_dir):
    try:
        names = sorted(name for name in _search_os.listdir(search_dir) if name.startswith("Calcfold"))
    except OSError:
        return None
    for name in names:
        path = _search_os.path.join(search_dir, name, "vasprun.xml")
        if _search_os.path.islink(path) or not _search_os.path.isfile(path):
            continue
        try:
            with open(path, "rb") as handle:
                head = handle.read(_SEARCH_VASPRUN_HEAD_BYTES)  # the generator block is at the top
        except OSError:
            continue
        match = _SEARCH_VERSION.search(head)
        if match:
            return match.group(1).decode("ascii", errors="replace")
    return None


def collect_search_evidence(context):
    """``context``: ``{"search_dir": <absolute path of the search directory on POWER>}``."""

    search_dir = str(context.get("search_dir") or "")
    evidence = {"schema": SEARCH_EVIDENCE_SCHEMA, "schema_version": SEARCH_EVIDENCE_SCHEMA_VERSION,
                "search_dir": search_dir}
    steps_dir = _search_os.path.join(search_dir, "bmd_evidence", "steps")
    try:
        ids = sorted(_search_os.listdir(steps_dir))
    except OSError as exc:
        evidence["archive"] = {"available": False, "problem": f"no step-evidence archive ({type(exc).__name__})"}
        ids = []
    else:
        evidence["archive"] = {"available": True, "truncated": len(ids) > _SEARCH_MAX_RECORDS}
    steps = {}
    for request_id in ids[:_SEARCH_MAX_RECORDS]:
        folder = _search_os.path.join(steps_dir, request_id)
        raw = _search_read(_search_os.path.join(folder, "record.json"))
        if raw is None:
            continue
        try:
            record = _search_json.loads(raw.decode("utf-8"))
        except ValueError:
            continue
        step = record.get("step")
        if not isinstance(step, int) or isinstance(step, bool):
            continue
        row = steps.setdefault(str(step), {"records": 0, "incar_sha256": {}, "without_incar": 0,
                                           "dispersion_applied": 0, "dispersion_decided": 0})
        row["records"] += 1
        launch = record.get("launch") or {}
        incar = _search_read(_search_os.path.join(folder, "INCAR"))
        if incar is None:
            row["without_incar"] += 1
        else:
            digest = _search_executed_incar_sha256(incar, launch.get("incar_appended") or "")
            row["incar_sha256"][digest] = row["incar_sha256"].get(digest, 0) + 1
        decision = launch.get("dispersion_decision")
        if isinstance(decision, dict):
            row["dispersion_decided"] += 1
            if decision.get("applied") is True:
                row["dispersion_applied"] += 1
    evidence["steps"] = steps
    evidence["vasp_version"] = _search_vasp_version(search_dir)
    return evidence
