"""Collect finished BMD runs of a chemical system from POWER (read-only).

One SSH connection, two bounded ``run_python`` calls (see ``remote_scan``):
the job-record scan, then the final-static outputs of the Relaxed Energy runs.
Which recipe a run used and where its final result is are decided here, with
BMD Compute's own code (``backend.results``), not on POWER.

Results are cached in process for ``CACHE_TTL_S`` per chemical system.
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable

from backend.calculations.registry import desired_output_from_workflow_spec
from backend.config import DEFAULT_LOGS_DIR, DEFAULT_REMOTE_PYTHON
from phase_diagram.compatibility import REQUIRED_RECIPE, RunRecord
from backend.remote import RemoteRunner

SCAN_TIMEOUT_S = 120
READ_TIMEOUT_S = 300
MAX_OUTPUT_READS = 200
STDOUT_MAX_BYTES = 16 * 1024 * 1024
CACHE_TTL_S = 600
CACHE_MAX_ENTRIES = 32

JSON_START = "__BMD_PHASE_DIAGRAM_JSON_START__"
JSON_END = "__BMD_PHASE_DIAGRAM_JSON_END__"

_CACHE: "OrderedDict[tuple[str, ...], tuple[float, dict]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


class CollectionError(RuntimeError):
    """The scan of BMD runs could not be completed."""


def _remote_source(call: str, arguments: dict) -> str:
    module_source = Path(__file__).with_name("remote_scan.py").read_text(encoding="utf-8")
    arguments_json = json.dumps(arguments, sort_keys=True)
    return (
        module_source
        + "\n\nif __name__ == '__main__':\n"
        + "    import json as _json\n"
        + f"    _arguments = _json.loads({arguments_json!r})\n"
        + f"    _result = {call}(**_arguments)\n"
        + f"    print({JSON_START!r})\n"
        + "    print(_json.dumps(_result, separators=(',', ':'), allow_nan=False))\n"
        + f"    print({JSON_END!r})\n"
    )


def _run_remote(runner: RemoteRunner, call: str, arguments: dict, *, timeout_s: float) -> dict:
    result = runner.run_python(
        _remote_source(call, arguments),
        python=DEFAULT_REMOTE_PYTHON,
        check=False,
        timeout_s=timeout_s,
    )
    if not result.ok:
        message = (result.stderr or result.stdout or "").strip().splitlines()
        raise CollectionError(message[-1] if message else f"remote scan exited with code {result.returncode}")
    stdout = result.stdout or ""
    if len(stdout.encode("utf-8")) > STDOUT_MAX_BYTES:
        raise CollectionError("remote scan returned an unexpectedly large payload")
    start = stdout.find(JSON_START)
    end = stdout.find(JSON_END, start + 1)
    if start < 0 or end < 0:
        raise CollectionError("remote scan returned no result")
    payload = json.loads(stdout[start + len(JSON_START):end].strip())
    if not isinstance(payload, dict):
        raise CollectionError("remote scan returned a non-object result")
    return payload


def _recipe_and_output_dir(submission_spec: dict) -> tuple[str | None, str | None]:
    from backend.results import results_location_from_submission_spec

    try:
        location = results_location_from_submission_spec(submission_spec)
    except Exception:
        return None, None
    workflow = location.get("workflow_spec")
    if workflow is None:
        return None, location.get("output_dir") or None
    try:
        recipe = desired_output_from_workflow_spec(workflow)
    except Exception:
        recipe = None
    return recipe, location.get("output_dir") or None


def collect_runs(
    elements: tuple[str, ...],
    *,
    runner_factory: Callable[[], RemoteRunner] | None = None,
    use_cache: bool = True,
) -> dict:
    """Return ``{"records": [RunRecord...], "scan": {...}, "collected_at": float}``."""

    key = tuple(sorted(elements))
    now = time.time()
    if use_cache:
        with _CACHE_LOCK:
            cached = _CACHE.get(key)
            if cached is not None and now - cached[0] < CACHE_TTL_S:
                return cached[1]

    from backend.remote_runtime import connected_remote_runner, default_connection_profile

    with connected_remote_runner(profile=default_connection_profile(), runner_factory=runner_factory) as runner:
        scan = _run_remote(
            runner,
            "scan_job_records",
            {"logs_dir": DEFAULT_LOGS_DIR, "elements": list(key)},
            timeout_s=SCAN_TIMEOUT_S,
        )
        records: list[RunRecord] = []
        to_read: list[RunRecord] = []
        for run in scan.get("runs") or []:
            spec = run.get("submission_spec") or {}
            recipe, output_dir = _recipe_and_output_dir(spec)
            record = RunRecord(
                job_id=str(run.get("job_id") or ""),
                run_dir=str((spec.get("paths") or {}).get("run_dir") or ""),
                recipe=recipe,
                potcar_functional=(spec.get("potcar") or {}).get("functional"),
                output_dir=output_dir,
            )
            records.append(record)
            if recipe == REQUIRED_RECIPE and output_dir:
                to_read.append(record)
        skipped_reads = max(0, len(to_read) - MAX_OUTPUT_READS)
        to_read = to_read[:MAX_OUTPUT_READS]
        if to_read:
            outputs = _run_remote(
                runner,
                "read_static_outputs",
                {"output_dirs": [record.output_dir for record in to_read]},
                timeout_s=READ_TIMEOUT_S,
            ).get("outputs") or []
            by_dir = {item.get("output_dir"): item for item in outputs if isinstance(item, dict)}
            for record in to_read:
                record.outputs = by_dir.get(record.output_dir) or {"error": "not read"}

    result = {
        "records": records,
        "scan": {
            "records_seen": scan.get("records_seen", 0),
            "records_total": scan.get("records_total", 0),
            "truncated": bool(scan.get("truncated")) or skipped_reads > 0,
            "skipped_reads": skipped_reads,
            "unreadable": scan.get("unreadable", 0),
        },
        "collected_at": now,
    }
    with _CACHE_LOCK:
        _CACHE[key] = (now, result)
        _CACHE.move_to_end(key)
        while len(_CACHE) > CACHE_MAX_ENTRIES:
            _CACHE.popitem(last=False)
    return result


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()
