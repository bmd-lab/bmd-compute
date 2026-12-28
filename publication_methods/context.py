"""The Methods section of a completed result, added by the web service after the results are loaded.

This package is deliberately outside ``backend/``: nothing here is part of the runtime package staged
to POWER, so its digest and every prepared attempt are unaffected. The results themselves are loaded
exactly as before (``backend.results.load_results_for_completed_job``). Afterwards, one read-only
remote command runs the standard-library evidence collector (``evidence.py``) against the run
directory that the results service resolved (``backend.results.resolve_results_location``), and the
Methods section is built locally from that evidence. Any failure leaves the result as it was.
"""

from __future__ import annotations

import json
import logging
import posixpath
import threading
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Callable

LOGGER = logging.getLogger(__name__)
EVIDENCE_SOURCE = Path(__file__).with_name("evidence.py")
SEARCH_EVIDENCE_SOURCE = Path(__file__).with_name("search_evidence.py")
EVIDENCE_JSON_START = "__BMD_METHODS_EVIDENCE_START__"
EVIDENCE_JSON_END = "__BMD_METHODS_EVIDENCE_END__"
EVIDENCE_TIMEOUT_S = 120
EVIDENCE_STDOUT_MAX_BYTES = 4 * 1024 * 1024
CACHE_MAX_ENTRIES = 16
_CACHE: OrderedDict[str, dict] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def methods_evidence_source() -> str:
    return EVIDENCE_SOURCE.read_text(encoding="utf-8")


def methods_context(location: dict, submission_spec: dict | None) -> dict | None:
    """Run directory, stage directories and Phonopy outputs of a run, as the collector reads them.

    ``location`` is the results service's own resolution (``resolve_results_location``). None when the
    run has no workflow to describe. Paths only; nothing is read here.
    """

    workflow_spec = location.get("workflow_spec")
    run_dir = str(location.get("run_dir") or "").rstrip("/")
    if workflow_spec is None or not run_dir:
        return None
    from backend.calculations.registry import workflow_stage_directories

    stages = list(workflow_spec.stages)
    names = workflow_stage_directories(workflow_spec)
    recorded = ((submission_spec or {}).get("paths") or {}).get("stage_dirs") or {}
    if names:
        directories = [str(recorded.get(name) or posixpath.join(run_dir, name)) for name in names]
    elif len(stages) == 1:
        directories = [str(location.get("output_dir") or run_dir)]
    else:
        return None
    context = {
        "run_dir": run_dir,
        "stages": [
            {
                "index": index,
                "stage_type": stage.stage_type.value,
                "theory": stage.theory.value,
                "modifiers": sorted(modifier.value for modifier in stage.modifiers),
                "dir": directory,
            }
            for index, (stage, directory) in enumerate(zip(stages, directories), start=1)
        ],
    }
    optional = location.get("optional_result_file_paths") or {}
    for key in ("phonopy_yaml", "phonon_dos"):
        if optional.get(key):
            context[key] = optional[key]
    return context


def remote_evidence_source(context: dict) -> str:
    """A self-contained script that prints the evidence of ``context`` between markers."""

    context_json = json.dumps(context, sort_keys=True, allow_nan=False)
    return (
        methods_evidence_source()
        + "\n\nif __name__ == '__main__':\n"
        + f"    _methods_evidence = collect_methods_evidence(_methods_json.loads({context_json!r}))\n"
        + f"    print({EVIDENCE_JSON_START!r})\n"
        + "    print(_methods_json.dumps(_methods_evidence, separators=(',', ':'), allow_nan=False))\n"
        + f"    print({EVIDENCE_JSON_END!r})\n"
    )


def evidence_from_stdout(stdout: str) -> dict:
    text = stdout or ""
    if len(text.encode("utf-8")) > EVIDENCE_STDOUT_MAX_BYTES:
        raise RuntimeError("the evidence collector returned an unexpectedly large payload")
    start = text.index(EVIDENCE_JSON_START) + len(EVIDENCE_JSON_START)
    end = text.index(EVIDENCE_JSON_END, start)
    evidence = json.loads(text[start:end].strip())
    if not isinstance(evidence, dict):
        raise RuntimeError("the evidence collector returned a non-object payload")
    return evidence


def _cache_key(result: dict, monitoring_result: dict | None) -> str | None:
    job_id = str((monitoring_result or {}).get("job_id") or result.get("job_id") or "").strip()
    run_dir = str(result.get("run_dir") or "").strip()
    return "|".join((job_id, run_dir, str(result.get("workdir") or ""))) if job_id and run_dir else None


def collect_evidence(
    monitoring_result: dict,
    submission_spec: dict | None,
    *,
    recorded_spec: dict | None = None,
    runner_factory: Callable | None = None,
) -> dict | None:
    """Read the Methods evidence of a completed run with one read-only remote command."""

    from backend.config import DEFAULT_REMOTE_PYTHON
    from backend.remote_runtime import (
        connected_remote_runner,
        connection_profile_from_submission_spec,
        default_connection_profile,
    )
    from backend.results import resolve_results_location

    profile = (
        connection_profile_from_submission_spec(submission_spec)
        if submission_spec is not None
        else default_connection_profile()
    )
    with connected_remote_runner(profile=profile, runner_factory=runner_factory) as runner:
        location = resolve_results_location(runner, monitoring_result, submission_spec)
        context = methods_context(location, submission_spec or recorded_spec)
        if context is None:
            return None
        command = runner.run_python(
            remote_evidence_source(context),
            python=location.get("remote_python") or DEFAULT_REMOTE_PYTHON,
            check=False,
            timeout_s=EVIDENCE_TIMEOUT_S,
        )
    if not command.ok:
        raise RuntimeError(f"the evidence collector exited with code {command.returncode}")
    return evidence_from_stdout(command.stdout)


def with_methods(
    result: dict | None,
    monitoring_result: dict | None,
    submission_spec: dict | None = None,
    *,
    recorded_spec: dict | None = None,
    runner_factory: Callable | None = None,
) -> dict | None:
    """``result`` with its ``methods`` section added when it is a successful result. Never raises.

    ``submission_spec`` is what the results were loaded with (it selects the connection and location
    exactly as for the results); ``recorded_spec`` is the job record's specification read by
    monitoring, used only for stage directories and prepared package versions.
    """

    if not isinstance(result, dict) or result.get("status") != "success" or "methods" in result:
        return result
    key = _cache_key(result, monitoring_result)
    if key is not None:
        with _CACHE_LOCK:
            if key in _CACHE:
                _CACHE.move_to_end(key)
                return {**result, "methods": deepcopy(_CACHE[key])}
    try:
        from publication_methods.render import build_methods

        evidence = collect_evidence(monitoring_result or {}, submission_spec, recorded_spec=recorded_spec,
                                    runner_factory=runner_factory)
        if evidence is None:
            return result
        methods = build_methods(evidence, result=result, submission_spec=submission_spec or recorded_spec)
    except Exception:
        LOGGER.exception("The Methods section could not be built; the result is shown without it.")
        return result
    if key is not None and methods.get("status") in ("complete", "review"):
        with _CACHE_LOCK:
            _CACHE[key] = deepcopy(methods)
            while len(_CACHE) > CACHE_MAX_ENTRIES:
                _CACHE.popitem(last=False)
    return {**result, "methods": methods}


def clear_methods_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()
        _SEARCH_CACHE.clear()


# ----------------------------------------------------------------- structure searches

_SEARCH_CACHE: OrderedDict[str, dict] = OrderedDict()


def remote_search_evidence_source(search_dir: str, finalist_contexts: dict[str, dict]) -> str:
    """One self-contained script: the search's evidence and every finished finalist static's evidence."""

    search_json = json.dumps({"search_dir": search_dir}, sort_keys=True, allow_nan=False)
    finalists_json = json.dumps(finalist_contexts, sort_keys=True, allow_nan=False)
    return (
        methods_evidence_source()
        + "\n\n" + SEARCH_EVIDENCE_SOURCE.read_text(encoding="utf-8")
        + "\n\nif __name__ == '__main__':\n"
        + "    _methods_evidence = {\n"
        + f"        'search': collect_search_evidence(_methods_json.loads({search_json!r})),\n"
        + "        'finalists': {key: collect_methods_evidence(value) for key, value in\n"
        + f"                      _methods_json.loads({finalists_json!r}).items()}},\n"
        + "    }\n"
        + f"    print({EVIDENCE_JSON_START!r})\n"
        + "    print(_methods_json.dumps(_methods_evidence, separators=(',', ':'), allow_nan=False))\n"
        + f"    print({EVIDENCE_JSON_END!r})\n"
    )


def finalist_contexts(finalists: dict | None) -> dict[str, dict]:
    """Finished finalist statics (one static stage in each output directory), keyed by finalist."""

    contexts = {}
    for member in (finalists or {}).get("members") or []:
        output_dir = str(member.get("output_dir") or "").rstrip("/")
        if not output_dir or (member.get("outputs") or {}).get("energy_ev_per_atom") is None:
            continue
        contexts[str(member["key"])] = {"run_dir": output_dir, "stages": [{
            "index": 1, "stage_type": "static", "theory": None,
            "modifiers": sorted((member.get("plan") or {}).get("modifiers") or []), "dir": output_dir}]}
    return contexts


def _search_cache_key(attempt_id: str, finalists: dict | None) -> str:
    members = (finalists or {}).get("members") or []
    finished = sorted(str(m.get("key")) for m in members
                      if (m.get("outputs") or {}).get("energy_ev_per_atom") is not None)
    return "|".join([attempt_id, str((finalists or {}).get("status")), str((finalists or {}).get("updated_at")),
                     ",".join(finished)])


def search_plan_and_location(attempt_id: str) -> tuple[dict, dict, str]:
    """The frozen plan record (checked against the attempt's digest), the cluster and the search directory."""

    from backend.structure_search.search_plan import PLAN_FILE, load_plan_text
    from backend.structure_search.staging import SEARCH_SUBDIR
    from compute_api.structure_search_browser import BrowserSearchStore
    from compute_api.structure_search_execution import SearchAttemptLedger

    store = BrowserSearchStore.from_environment()
    ledger = SearchAttemptLedger(store.root)
    record = ledger.read(attempt_id)
    from compute_api.structure_search_browser import TERMINAL_STATES

    if not record or record.get("state") not in TERMINAL_STATES:
        raise RuntimeError("the search has not ended")
    directory = ledger.preparations_dir / record["attempt_id"] / record["preparation"]["directory"]
    plan = load_plan_text((directory / PLAN_FILE).read_text(encoding="utf-8"))
    if plan.digest != record["plan_digest"]:
        raise RuntimeError("the frozen plan does not match the attempt's plan digest")
    spec = record["staging"]["spec"]
    return plan.record, spec["cluster"], posixpath.join(str(spec["paths"]["run_dir"]).rstrip("/"), SEARCH_SUBDIR)


def collect_search_evidence(attempt_id: str, finalists: dict | None, *,
                            runner_factory: Callable | None = None) -> tuple[dict, dict, dict]:
    """The plan, the search evidence and the finalist evidence, with one read-only remote command."""

    from backend.config import DEFAULT_REMOTE_PYTHON
    from backend.remote_runtime import connected_remote_runner, connection_profile_from_cluster
    from compute_api import execution

    plan, cluster, search_dir = search_plan_and_location(attempt_id)
    with connected_remote_runner(profile=connection_profile_from_cluster(cluster),
                                 runner_factory=runner_factory or execution.RUNNER_FACTORY) as runner:
        command = runner.run_python(remote_search_evidence_source(search_dir, finalist_contexts(finalists)),
                                    python=DEFAULT_REMOTE_PYTHON, check=False, timeout_s=EVIDENCE_TIMEOUT_S)
    if not command.ok:
        raise RuntimeError(f"the search evidence collector exited with code {command.returncode}")
    evidence = evidence_from_stdout(command.stdout)
    return plan, evidence.get("search") or {}, evidence.get("finalists") or {}


def with_search_methods(view_context: dict, attempt_id: str, *, collect: Callable | None = None) -> dict:
    """``view_context`` (a structure-search page context) with ``methods`` added once the search has
    ended, in any terminal state, and its results are fetched; the state is written into the text
    (item 31, 28 Dec 2026; up to v1.11.0, feb3628, completed searches only). Never raises: any failure
    leaves the page as it was.

    ``collect``: ``(attempt_id, finalists) -> (plan, search_evidence, finalist_evidence)``; injectable
    for tests (default :func:`collect_search_evidence`).
    """

    from compute_api.structure_search_browser import TERMINAL_STATES

    if not isinstance(view_context, dict) or view_context.get("state") not in TERMINAL_STATES \
            or not view_context.get("results") or "methods" in view_context:
        return view_context
    finalists = view_context.get("finalists")
    key = _search_cache_key(attempt_id, finalists)
    with _CACHE_LOCK:
        if key in _SEARCH_CACHE:
            _SEARCH_CACHE.move_to_end(key)
            return {**view_context, "methods": deepcopy(_SEARCH_CACHE[key])}
    try:
        from publication_methods.search_render import build_search_methods

        plan, search_evidence, finalist_evidence = (collect or collect_search_evidence)(attempt_id, finalists)
        methods = build_search_methods(plan, search_evidence, finalists, finalist_evidence,
                                       search_state=view_context.get("state"))
    except Exception:
        LOGGER.exception("The structure-search Methods could not be built; the page is shown without them.")
        return view_context
    if methods.get("status") in ("complete", "review"):
        with _CACHE_LOCK:
            _SEARCH_CACHE[key] = deepcopy(methods)
            while len(_SEARCH_CACHE) > CACHE_MAX_ENTRIES:
                _SEARCH_CACHE.popitem(last=False)
    return {**view_context, "methods": methods}
