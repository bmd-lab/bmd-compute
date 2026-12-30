"""Submit a USPEX structure search from the website (the students' route).

The browser calls the same in-process functions as the machine API's
structure-search routes (prepare, stage, promote, submit, observe, cancel),
under the fixed principal ``browser:structure_search``; nothing goes over the
machine API's HTTP interface, so the browser route never needs the machine
API opened to non-loopback clients. The colon cannot occur in a token
principal, so the two can never own each other's attempts.

Production gate: the same switch as the machine API's search writes,
``BMD_STRUCTURE_SEARCH_EXECUTION=enabled`` in the service environment. Without
it the page plans and shows the confirmation but refuses to submit; observing
and cancelling a search already submitted always work.

Submission limits (``SEARCH_LIMITS``: BMD Lab policy D-034, v0.3.5, in force from 24 Dec
2026), enforced here, on the server:

- a search submitted through the website is the student's own submission
  (policy L6.6), so the D-007 autonomous-agent limits do not apply; L6.3 does;
- at most ``MAX_WALLTIME`` (10 days) of walltime per search;
- no website cap on concurrent searches or on nodes (``MAX_ACTIVE_SEARCHES``
  and ``MAX_NODES`` are ``None``): POWER and SLURM allocate (L6.2). If a cap
  is set again, it is counted under the attempt ledger's lock, as before;
- no automatic retry (``AUTOMATIC_RETRIES = 0``). A failed submission is
  shown with its reason; continuing the same attempt is the user's explicit
  choice, and the attempt lifecycle never runs ``sbatch`` twice.

The user acknowledges the exact resource request (its ``resources_sha256``)
on the confirmation page; staging must reproduce that digest or the
submission stops before promotion.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

LOGGER = logging.getLogger(__name__)

PRINCIPAL = "browser:structure_search"
EXECUTION_ENV = "BMD_STRUCTURE_SEARCH_EXECUTION"
# The website's structure-search limits, in one place. Source: BMD Lab policy D-034 (v0.3.5, in
# force from 24 Dec 2026). A policy change edits a value here and the test that pins it
# (tests/test_structure_search_browser.py); every check, message and page reads these values.
# ``None`` means the website sets no cap of its own (POWER and SLURM allocate, policy L6.2).
SEARCH_LIMITS: dict[str, Any] = {
    "decision": "D-034 (BMD Lab policy v0.3.5, in force from 24 Dec 2026)",
    "max_active": None,  # website searches being submitted, queued or running at once
    "max_nodes": None,
    "max_walltime": "240:00:00",  # 10 days; H:MM:SS, as SLURM takes it
    "automatic_retries": 0,
}
LIMITS_DECISION = SEARCH_LIMITS["decision"]
MAX_ACTIVE_SEARCHES = SEARCH_LIMITS["max_active"]
MAX_NODES = SEARCH_LIMITS["max_nodes"]
MAX_WALLTIME = SEARCH_LIMITS["max_walltime"]
AUTOMATIC_RETRIES = SEARCH_LIMITS["automatic_retries"]


def _seconds(walltime: str) -> int:
    hours, minutes, seconds = (int(part) for part in walltime.split(":"))
    return hours * 3600 + minutes * 60 + seconds


MAX_WALLTIME_SECONDS = _seconds(MAX_WALLTIME)

RECORD_SCHEMA = "bmd_compute.structure_search_browser_record"
RECORD_SCHEMA_VERSION = 1
STATUS_SUBMITTING = "submitting"
STATUS_SUBMITTED = "submitted"
STATUS_FAILED = "submit_failed"

# Ledger states that hold a place in the queue (being submitted, queued or running).
_ACTIVE_LEDGER_STATES = frozenset({
    "PREPARING", "PREPARED_LOCALLY", "STAGING", "STAGED", "PREPARED",
    "SUBMITTING", "SUBMITTED", "SUBMISSION_UNCERTAIN", "CANCEL_REQUESTED",
})
TERMINAL_STATES = ("SEARCH_COMPLETED", "SEARCH_FAILED", "SEARCH_CANCELLED", "SEARCH_TIMED_OUT")

# Every results<N>/ folder USPEX wrote is fetched, whole: USPEX numbers them results1, results2, ... with no
# gap (manual §3.2, §4.7). A file that cannot be read safely is listed and the rest are returned. (Up to
# v1.11.0, feb3628: at most 10 folders, and a file over 16 MiB or unreadable refused the whole fetch.)
RESULTS_FILES = ("Individuals", "BESTIndividuals", "Parameters.txt", "good_structures_POSCARS", "gatheredPOSCARS")

_THREADS: dict[str, threading.Thread] = {}
_THREADS_LOCK = threading.Lock()


class BrowserSearchError(Exception):
    """A refusal or failure to show on the page (never a raw exception text)."""

    def __init__(self, code: str, message: str, *, status_code: int = 409):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def execution_enabled(environ: Mapping[str, str] | None = None) -> bool:
    return (environ if environ is not None else os.environ).get(EXECUTION_ENV, "") == "enabled"


# ------------------------------------------------------------------ store


class BrowserSearchStore:
    """One small JSON record per website search, beside the attempt ledger."""

    def __init__(self, root: Path):
        self.root = root
        self.records_dir = root / "structure_search_browser" / "searches"
        self.results_dir = root / "structure_search_browser" / "results"

    @classmethod
    def from_environment(cls) -> "BrowserSearchStore":
        from compute_api.ledger import AttemptLedger, LedgerUnavailable

        try:
            root = AttemptLedger.state_root_from_environment()
        except LedgerUnavailable:
            raise BrowserSearchError(
                "state_unavailable",
                "Structure-search submission is not configured on this service (no service state directory).",
                status_code=503,
            ) from None
        store = cls(root)
        store.records_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        store.results_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        return store

    @contextmanager
    def locked(self) -> Iterator[None]:
        from compute_api.ledger import AttemptLedger, LedgerUnavailable

        try:
            with AttemptLedger(self.root).locked():
                yield
        except LedgerUnavailable:
            raise BrowserSearchError("state_unavailable", "Service state locking is unavailable.",
                                     status_code=503) from None

    def _path(self, attempt_id: str) -> Path:
        from compute_api.ledger import canonical_attempt_id

        if canonical_attempt_id(attempt_id) != attempt_id:
            raise BrowserSearchError("not_found", "No such structure search.", status_code=404)
        return self.records_dir / f"{attempt_id}.json"

    def read(self, attempt_id: str) -> dict | None:
        try:
            return json.loads(self._path(attempt_id).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def write(self, record: dict) -> None:
        path = self._path(record["attempt_id"])
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)

    def update(self, attempt_id: str, **changes: Any) -> dict:
        with self.locked():
            record = self.read(attempt_id)
            if record is None:
                raise BrowserSearchError("not_found", "No such structure search.", status_code=404)
            record.update(changes)
            record["updated_at"] = _now()
            self.write(record)
            return record

    def records(self) -> list[dict]:
        found = []
        for path in self.records_dir.glob("*.json"):
            try:
                found.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return found


def _now() -> str:
    from compute_api.ledger import isoformat, utc_now

    return isoformat(utc_now())


# --------------------------------------------------------------- planning


def search_settings(*, min_atoms=None, max_atoms=None, num_generations=None, walltime=None) -> dict[str, Any]:
    """The browser's optional search settings, as the machine API's ``search`` object (only those given)."""

    settings: dict[str, Any] = {}
    for key, value in (("min_atoms", min_atoms), ("max_atoms", max_atoms), ("num_generations", num_generations)):
        text = "" if value is None else str(value).strip()
        if text:
            settings[key] = int(text) if text.lstrip("-").isdigit() else text
    if walltime is not None and str(walltime).strip():
        settings["walltime"] = str(walltime).strip()
    return settings


def _plan(formula: str, settings: Mapping[str, Any], expected_plan_digest: str | None = None):
    from backend.structure_search.planning import StructureSearchPlanRequest, plan_structure_search

    return plan_structure_search(
        StructureSearchPlanRequest(formula=formula, expected_plan_digest=expected_plan_digest, **dict(settings))
    )


def limit_problems(request: Mapping[str, Any]) -> list[str]:
    """Which website resource limits (D-034) a search's SLURM request breaks (empty when none)."""

    from backend.calculations.resources import walltime_seconds

    problems = []
    if MAX_NODES is not None and int(request.get("nodes") or 0) > MAX_NODES:
        problems.append(f"The search asks for {request.get('nodes')} nodes; at most {MAX_NODES} are allowed.")
    if walltime_seconds(str(request.get("walltime"))) > MAX_WALLTIME_SECONDS:
        problems.append(f"The search asks for {request.get('walltime')} of walltime; at most "
                        f"{MAX_WALLTIME} is allowed.")
    return problems


def _is_active(record: Mapping[str, Any], ledger_state: str | None) -> bool:
    if record.get("status") == STATUS_FAILED and ledger_state not in (
            "SUBMITTING", "SUBMITTED", "SUBMISSION_UNCERTAIN", "CANCEL_REQUESTED"):
        return False
    if ledger_state is None:
        return record.get("status") == STATUS_SUBMITTING
    return ledger_state in _ACTIVE_LEDGER_STATES


def active_searches(store: BrowserSearchStore) -> list[dict]:
    from compute_api.structure_search_execution import SearchAttemptLedger

    ledger = SearchAttemptLedger(store.root)
    active = []
    for record in store.records():
        try:
            stored = ledger.read(record["attempt_id"])
        except Exception:  # noqa: BLE001 - an unreadable record still holds its place
            stored = None
            if record.get("status") != STATUS_FAILED:
                active.append(record)
            continue
        if _is_active(record, (stored or {}).get("state")):
            active.append(record)
    return active


def review(formula: str, settings: Mapping[str, Any]) -> dict[str, Any]:
    """The confirmation page: the plan, the exact resource request and whether it may be submitted (no POWER)."""

    from backend.structure_search.job import resource_request_sha256, resource_request_view

    result = _plan(formula, settings)
    plan = result.plan
    resources = resource_request_view(plan)
    problems = limit_problems(resources["request"])
    active = None
    try:
        active = len(active_searches(BrowserSearchStore.from_environment()))
    except BrowserSearchError as exc:
        problems.append(exc.message)
    if MAX_ACTIVE_SEARCHES is not None and active is not None and active >= MAX_ACTIVE_SEARCHES:
        problems.append(f"{active} website structure searches are already being submitted, queued or running; "
                        f"at most {MAX_ACTIVE_SEARCHES} are allowed at once.")
    if not execution_enabled():
        problems.append("Structure-search submission is switched off on this service "
                        f"({EXECUTION_ENV} is not 'enabled').")
    return {
        "formula": formula,
        "settings": dict(settings),
        "preview": result.preview(),
        "plan_digest": plan.digest,
        "resources": resources,
        "resources_sha256": resource_request_sha256(plan),
        "active_searches": active,
        "limits": dict(SEARCH_LIMITS),
        "problems": problems,
        "can_submit": not problems,
    }


# ----------------------------------------------------------------- submit


def start(formula: str, settings: Mapping[str, Any], *, expected_plan_digest: str, resources_sha256: str,
          acknowledged: bool, launch: bool = True) -> str:
    """Accept a confirmed submission: re-check everything, reserve a place, prepare locally, then submit."""

    from backend.structure_search.job import resource_request_sha256, resource_request_view
    from backend.structure_search.search_plan import STALE_PLAN_CODE, SearchPlanError
    from compute_api.schemas import PlanRequestError, parse_structure_search_attempt_request
    from compute_api.structure_search_execution import prepare_search_attempt

    if not execution_enabled():
        raise BrowserSearchError("execution_disabled", "Structure-search submission is switched off on this "
                                 "service; nothing was submitted.", status_code=503)
    if not acknowledged:
        raise BrowserSearchError("not_acknowledged", "Tick the box to acknowledge the resource request.")
    try:
        result = _plan(formula, settings, expected_plan_digest)
    except SearchPlanError as exc:
        if exc.code == STALE_PLAN_CODE:
            raise BrowserSearchError("plan_changed", "The search plan has changed since you reviewed it; "
                                     "review it again.") from None
        raise
    plan = result.plan
    if resource_request_sha256(plan) != resources_sha256:
        raise BrowserSearchError("resources_changed", "The resource request has changed since you reviewed it; "
                                 "review it again.")
    problems = limit_problems(resource_request_view(plan)["request"])
    if problems:
        raise BrowserSearchError("limit_exceeded", " ".join(problems))
    try:
        shape = parse_structure_search_attempt_request(
            {"formula": formula, "search": dict(settings), "expected_plan_digest": expected_plan_digest})
    except PlanRequestError:
        raise BrowserSearchError("invalid_request", "The search settings are invalid; review them again.") from None

    store = BrowserSearchStore.from_environment()
    attempt_id = str(uuid.uuid4())
    with store.locked():  # the count and the reservation happen together
        active = len(active_searches(store))
        # bmd-criterion: none - a submission limit, None in production (D-034: no concurrency cap); judges no result
        if MAX_ACTIVE_SEARCHES is not None and active >= MAX_ACTIVE_SEARCHES:
            raise BrowserSearchError(
                "too_many_active", f"{active} website structure searches are already being submitted, queued or "
                f"running; at most {MAX_ACTIVE_SEARCHES} are allowed at once. Nothing was submitted.")
        now = _now()
        store.write({
            "schema": RECORD_SCHEMA, "schema_version": RECORD_SCHEMA_VERSION,
            "attempt_id": attempt_id, "principal": PRINCIPAL,
            "formula": formula, "settings": dict(settings),
            "plan_digest": plan.digest, "resources_sha256": resources_sha256,
            "generator": dict(result.preview().get("generator") or {}),
            "acknowledged_at": now, "created_at": now, "updated_at": now,
            "status": STATUS_SUBMITTING, "error": None, "job_id": None,
            "automatic_retries": AUTOMATIC_RETRIES,
        })
    try:
        prepare_search_attempt(search_planner=_plan_request, principal=PRINCIPAL,
                               attempt_id=attempt_id, shape=shape)
    except Exception as exc:  # noqa: BLE001 - recorded, never echoed raw
        _record_failure(store, attempt_id, exc, step="preparation")
        raise BrowserSearchError("preparation_failed", "BMD Compute could not prepare this search; nothing was "
                                 "sent to POWER.") from None
    if launch:
        start_submission(attempt_id)
    return attempt_id


def _plan_request(request):
    from backend.structure_search.planning import plan_structure_search

    return plan_structure_search(request)


def _record_failure(store: BrowserSearchStore, attempt_id: str, exc: Exception, *, step: str) -> None:
    code = getattr(exc, "code", None) or type(exc).__name__
    message = getattr(exc, "message", None) or "The submission failed."
    LOGGER.warning("Website structure search %s failed at %s (%s).", attempt_id, step, code)
    store.update(attempt_id, status=STATUS_FAILED, error={"step": step, "code": str(code), "message": str(message)})


def submit_attempt(attempt_id: str, *, store: BrowserSearchStore | None = None) -> dict:
    """Carry one prepared website search through staging, promotion and submission (sbatch at most once).

    Each step is taken from the attempt's ledger state, so continuing an
    interrupted attempt resumes where it stopped; the submission step itself
    reconciles an uncertain submission instead of repeating ``sbatch``.
    """

    from compute_api.schemas import (
        StructureSearchPromotionRequestShape,
        StructureSearchStagingRequestShape,
        StructureSearchSubmissionRequestShape,
    )
    from compute_api.structure_search_execution import lookup_search_attempt, stage_search_attempt
    from compute_api.structure_search_promotion import promote_search_attempt
    from compute_api.structure_search_submission import submit_search_attempt

    store = store or BrowserSearchStore.from_environment()
    record = store.read(attempt_id)
    if record is None:
        raise BrowserSearchError("not_found", "No such structure search.", status_code=404)
    digest, acknowledged = record["plan_digest"], record["resources_sha256"]
    step = "staging"
    try:
        state = lookup_search_attempt(principal=PRINCIPAL, attempt_id=attempt_id)["state"]
        if state in ("PREPARED_LOCALLY", "STAGING"):
            staged = stage_search_attempt(principal=PRINCIPAL, attempt_id=attempt_id,
                                          shape=StructureSearchStagingRequestShape(expected_plan_digest=digest))
            state = staged["state"]
        if state == "STAGED":
            step = "promotion"
            current = lookup_search_attempt(principal=PRINCIPAL, attempt_id=attempt_id)
            staged_sha = (current.get("resources") or {}).get("resources_sha256")
            if staged_sha not in (None, acknowledged):
                raise BrowserSearchError("resources_changed", "Staging produced a different resource request from "
                                         "the one you acknowledged; nothing was submitted.")
            promote_search_attempt(principal=PRINCIPAL, attempt_id=attempt_id, shape=StructureSearchPromotionRequestShape(
                expected_plan_digest=digest, resources_sha256=acknowledged))
            state = lookup_search_attempt(principal=PRINCIPAL, attempt_id=attempt_id)["state"]
        if state in ("PREPARED", "SUBMITTING", "SUBMISSION_UNCERTAIN"):
            step = "submission"
            current = lookup_search_attempt(principal=PRINCIPAL, attempt_id=attempt_id)
            job_script = (((current.get("promotion") or {}).get("job_script")) or {}).get("sha256")
            response = submit_search_attempt(principal=PRINCIPAL, attempt_id=attempt_id,
                                             shape=StructureSearchSubmissionRequestShape(
                                                 expected_plan_digest=digest, job_script_sha256=job_script,
                                                 resources_sha256=acknowledged))
            state = response["state"]
        final = lookup_search_attempt(principal=PRINCIPAL, attempt_id=attempt_id)
    except Exception as exc:  # noqa: BLE001 - recorded, never echoed raw
        _record_failure(store, attempt_id, exc, step=step)
        raise
    job_id = (final.get("submission") or {}).get("job_id")
    if final["state"] in ("SUBMITTED", "CANCEL_REQUESTED", *TERMINAL_STATES):
        return store.update(attempt_id, status=STATUS_SUBMITTED, job_id=job_id, error=None)
    return store.update(attempt_id, status=STATUS_FAILED, job_id=job_id, error={
        "step": step, "code": final["state"].lower(),
        "message": "The submission did not reach SLURM with certainty; the attempt is kept as it is. "
                   "Use Continue submission to reconcile it (sbatch is never run twice)."})


def start_submission(attempt_id: str, **kwargs) -> bool:
    """Run :func:`submit_attempt` in a background thread; False if one is already running for it."""

    with _THREADS_LOCK:
        thread = _THREADS.get(attempt_id)
        if thread is not None and thread.is_alive():
            return False

        def run() -> None:
            try:
                submit_attempt(attempt_id, **kwargs)
            except Exception:  # noqa: BLE001 - already recorded on the search
                LOGGER.info("Website structure search %s stopped; see its record.", attempt_id)

        thread = threading.Thread(target=run, name=f"structure-search-{attempt_id[:8]}", daemon=True)
        _THREADS[attempt_id] = thread
        thread.start()
        return True


def submission_running(attempt_id: str) -> bool:
    with _THREADS_LOCK:
        thread = _THREADS.get(attempt_id)
        return thread is not None and thread.is_alive()


def continue_submission(attempt_id: str) -> bool:
    """The user's explicit choice to continue an interrupted or failed attempt (never automatic)."""

    if not execution_enabled():
        raise BrowserSearchError("execution_disabled", "Structure-search submission is switched off on this "
                                 "service; nothing was submitted.", status_code=503)
    store = BrowserSearchStore.from_environment()
    record = store.read(attempt_id)
    if record is None:
        raise BrowserSearchError("not_found", "No such structure search.", status_code=404)
    # bmd-criterion: none - BMD's own submission/lifecycle state machine: which step comes next; judges no result
    if record["status"] == STATUS_SUBMITTED:
        return False
    store.update(attempt_id, status=STATUS_SUBMITTING, error=None)
    return start_submission(attempt_id)


# -------------------------------------------------------------- monitoring


def view(attempt_id: str) -> dict[str, Any]:
    from compute_api.execution import ExecutionError
    from compute_api.structure_search_execution import lookup_search_attempt

    store = BrowserSearchStore.from_environment()
    record = store.read(attempt_id)
    if record is None:
        raise BrowserSearchError("not_found", "No such structure search.", status_code=404)
    try:
        attempt = lookup_search_attempt(principal=PRINCIPAL, attempt_id=attempt_id)
    except ExecutionError:
        attempt = None
    results = read_results(attempt_id, store=store)
    state = (attempt or {}).get("state")
    return {
        "record": record,
        "attempt": attempt,
        "state": state,
        "submitting": submission_running(attempt_id),
        "can_continue": record["status"] != STATUS_SUBMITTED and not submission_running(attempt_id)
        and state not in (*TERMINAL_STATES, "SUBMITTED", "CANCEL_REQUESTED"),
        "can_observe": bool((attempt or {}).get("observation_available")),
        "can_cancel": bool((attempt or {}).get("cancellation_available")),
        # Every terminal state (item 1, 28 Dec 2026; up to v1.11.0, feb3628, SEARCH_COMPLETED only).
        "can_fetch_results": state in TERMINAL_STATES,
        "results": results,
    }


def recent(limit: int = 20) -> list[dict]:
    try:
        store = BrowserSearchStore.from_environment()
    except BrowserSearchError:
        return []
    records = store.records()
    records.sort(key=lambda record: record.get("created_at") or "", reverse=True)
    return records[:limit]


def observe(attempt_id: str) -> dict:
    from compute_api.structure_search_monitoring import observe_search_attempt

    return observe_search_attempt(principal=PRINCIPAL, attempt_id=attempt_id)


def cancel(attempt_id: str, *, confirmed: bool) -> dict:
    from compute_api.schemas import StructureSearchCancellationRequestShape
    from compute_api.structure_search_execution import lookup_search_attempt
    from compute_api.structure_search_monitoring import cancel_search_attempt

    if not confirmed:
        raise BrowserSearchError("not_confirmed", "Tick the box to confirm the cancellation.")
    attempt = lookup_search_attempt(principal=PRINCIPAL, attempt_id=attempt_id)
    job_id = (attempt.get("submission") or {}).get("job_id")
    if not job_id:
        raise BrowserSearchError("not_submitted", "This search has no SLURM job to cancel.")
    return cancel_search_attempt(principal=PRINCIPAL, attempt_id=attempt_id, shape=StructureSearchCancellationRequestShape(
        expected_plan_digest=attempt["plan_digest"], job_id=str(job_id)))


# ----------------------------------------------------------------- results


def fetch_results(attempt_id: str) -> dict:
    """Copy an ended search's USPEX result tables from POWER (read-only) and summarise them.

    Every terminal state is fetched (completed, failed, cancelled, timed out): the candidates USPEX
    evaluated are returned, marked with the search's state (item 1, 28 Dec 2026). A search still
    running is not fetched, since USPEX is still writing the tables.
    """

    from backend.remote_runtime import connected_remote_runner, connection_profile_from_cluster
    from backend.secure_remote_read import ContainedReadError
    from backend.structure_search.results import summarise_search
    from backend.structure_search.staging import SEARCH_SUBDIR
    from compute_api import execution
    from compute_api.structure_search_execution import SearchAttemptLedger

    store = BrowserSearchStore.from_environment()
    if store.read(attempt_id) is None:
        raise BrowserSearchError("not_found", "No such structure search.", status_code=404)
    stored = SearchAttemptLedger(store.root).read(attempt_id)
    # bmd-criterion: none - BMD's own submission/lifecycle state machine: which step comes next; judges no result
    if not stored or stored.get("principal") != PRINCIPAL or stored.get("state") not in TERMINAL_STATES:
        raise BrowserSearchError("not_ended", "Results are available once the search has ended.")
    spec = stored["staging"]["spec"]
    run_dir = spec["paths"]["run_dir"]
    local = store.results_dir / attempt_id / SEARCH_SUBDIR
    copied: list[str] = []
    unreadable: list[dict] = []
    with connected_remote_runner(profile=connection_profile_from_cluster(spec["cluster"]),
                                 runner_factory=execution.RUNNER_FACTORY) as runner:
        index = 0
        while True:
            index += 1
            folder = f"results{index}"
            found = False
            for name in RESULTS_FILES:
                try:
                    data = runner.read_contained_file(run_dir, [SEARCH_SUBDIR, folder, name], max_bytes=None)
                except ContainedReadError as exc:
                    if exc.code == "missing":
                        continue
                    unreadable.append({"file": f"{folder}/{name}", "reason": exc.code})
                    found = True
                    continue
                target = local / folder / name
                target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                target.write_bytes(data)
                copied.append(f"{folder}/{name}")
                found = True
            if not found:
                break
    if not copied:
        raise BrowserSearchError("results_missing", "No USPEX result tables were found for this search.",
                                 status_code=404)
    summary = summarise_search(str(local))
    summary["calculation_dir"] = f"{run_dir}/{SEARCH_SUBDIR}"
    document = {"fetched_at": _now(), "search_state": stored["state"], "files": copied, "unreadable": unreadable,
                "summary": summary}
    (store.results_dir / attempt_id / "summary.json").write_text(json.dumps(document, indent=1), encoding="utf-8")
    return document


def read_results(attempt_id: str, *, store: BrowserSearchStore | None = None) -> dict | None:
    store = store or BrowserSearchStore.from_environment()
    try:
        return json.loads((store.results_dir / attempt_id / "summary.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


__all__ = [
    "AUTOMATIC_RETRIES", "BrowserSearchError", "BrowserSearchStore", "EXECUTION_ENV", "LIMITS_DECISION",
    "MAX_ACTIVE_SEARCHES", "MAX_NODES", "MAX_WALLTIME", "MAX_WALLTIME_SECONDS", "PRINCIPAL", "SEARCH_LIMITS", "active_searches", "cancel",
    "continue_submission", "execution_enabled", "fetch_results", "limit_problems", "observe", "read_results",
    "recent", "review", "search_settings", "start", "start_submission", "submission_running", "submit_attempt",
    "view",
]
