"""Finalist refinement of a website structure search (PR B).

When a website search has completed and its results have been fetched, the
finalists are selected locally (``finalists.select_finalists_from_search``:
every candidate within 5 meV/atom of the lowest, none grouped by BMD) and each is planned
as a phase-diagram static (``finalists.FINAL_EVALUATION_DESIRED_OUTPUT``):
BMD's ordinary Static Energy with every dispersion correction removed, SOC
and the other treatments as BMD applies them. The page shows the finalists,
their planned statics and their cost; nothing is submitted until the user
confirms (the trigger is the user's, not automatic: the website has no
background scheduler that sees a search finish, and the number of finalists,
hence the cost, is only known after the search).

Each finalist static is an ordinary calculation attempt, executed in-process
with ``compute_api.execution.execute_attempt`` under the website's search
principal, with an attempt ID derived from the search and the finalist (so a
repeated or resumed submission never doubles a job). Refreshing reads each
finished static on POWER (read-only): the final energy, a check that no
``IVDW`` was set, and for an SOC static its final moments
(``finalists.soc_moment_check``) on its OSZICAR and OUTCAR.
"""

from __future__ import annotations

import gzip
import json
import logging
import threading
import uuid
from typing import Any, Callable

from compute_api.structure_search_browser import (
    PRINCIPAL,
    BrowserSearchError,
    BrowserSearchStore,
    _now,
    execution_enabled,
    read_results,
)

LOGGER = logging.getLogger(__name__)

RECORD_SCHEMA = "bmd_compute.structure_search_browser_finalists"
RECORD_SCHEMA_VERSION = 1
STATUS_REVIEW = "review"
STATUS_SUBMITTING = "submitting"
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"

MEMBER_TO_CALCULATE = "to_calculate"
MEMBER_SUBMITTED = "submitted"
MEMBER_SUBMIT_FAILED = "submit_failed"

CAMPAIGN_LABEL = "uspex_finalists"
_NAMESPACE = uuid.UUID("6f1c3a52-7d0e-4c55-9a39-1b3c5e0f2a71")

_THREADS: dict[str, threading.Thread] = {}
_THREADS_LOCK = threading.Lock()


def _path(store: BrowserSearchStore, attempt_id: str):
    store._path(attempt_id)  # validates the ID
    return store.results_dir / attempt_id / "finalists.json"


def read(attempt_id: str, *, store: BrowserSearchStore | None = None) -> dict | None:
    store = store or BrowserSearchStore.from_environment()
    try:
        return json.loads(_path(store, attempt_id).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _write(store: BrowserSearchStore, record: dict) -> None:
    import os

    path = _path(store, record["search_attempt_id"])
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _update(store: BrowserSearchStore, attempt_id: str, mutate: Callable[[dict], None]) -> dict:
    with store.locked():
        record = read(attempt_id, store=store)
        if record is None:
            raise BrowserSearchError("no_finalists", "No finalists have been selected for this search.")
        mutate(record)
        record["updated_at"] = _now()
        _write(store, record)
        return record


def finalist_attempt_id(search_attempt_id: str, key: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{search_attempt_id}/{key}"))


def _default_member_planner():
    from phase_diagram.planning import plan_member

    return plan_member


def _soc_kept(structure_text: str, modifiers: list[str]) -> bool:
    """False only if BMD's ordinary static would apply SOC and the recipe's plan does not."""

    import main

    ordinary = main.plan_calculation_request(structure_text=structure_text, fmt="poscar", desired_output="energy_only")
    ordinary_soc = any(getattr(m, "value", m) == "soc" for stage in ordinary.workflow_spec.stages for m in stage.modifiers)
    return not ordinary_soc or "soc" in modifiers


# ----------------------------------------------------------------- select


def _search_runtime_digest(attempt_id: str, store: BrowserSearchStore) -> str | None:
    """The runtime package digest the search was staged with (its ledger record), if recorded."""

    from compute_api.structure_search_execution import SearchAttemptLedger

    try:
        stored = SearchAttemptLedger(store.root).read(attempt_id) or {}
    except Exception:  # noqa: BLE001 - an unreadable record is reported as unrecorded
        return None
    return (stored.get("staging") or {}).get("runtime_manifest_digest")


def planned_with(attempt_id: str, search: dict, store: BrowserSearchStore) -> dict:
    """Which BMD Compute planned these finalists, and whether the search ran on an earlier package.

    Finalists are always planned with the code running now; a search submitted
    before an upgrade keeps its own plan digest and runtime package, and the
    record says so rather than hiding the difference.
    """

    from backend.calculations.capabilities import git_provenance
    from compute_api.execution import current_runtime_digest

    git = git_provenance()
    current = current_runtime_digest()
    search_package = _search_runtime_digest(attempt_id, store)
    if search_package is None:
        note = ("The runtime package this search ran with is not recorded; the finalists were planned with the "
                "BMD Compute code running now.")
    elif search_package != current:
        note = ("This search was planned and run on an earlier BMD Compute runtime package; its finalists were "
                "planned with the code running now. The search keeps its own plan digest.")
    else:
        note = None
    return {
        "commit": git.get("commit"),
        "dirty": git.get("dirty"),
        "runtime_package_sha256": current,
        "search_runtime_package_sha256": search_package,
        "search_plan_digest": search.get("plan_digest"),
        "search_commit": (search.get("generator") or {}).get("commit"),
        "same_package_as_search": search_package == current,
        "note": note,
    }


def _analysis_versions() -> dict[str, str]:
    from importlib import metadata

    versions = {}
    for package in ("pymatgen", "pymatgen-core"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


def select(attempt_id: str, *, member_planner: Callable | None = None, soc_kept: Callable | None = None) -> dict:
    """Select and plan the finalists of an ended website search (local; nothing is submitted)."""

    from backend.structure_search import finalists
    from backend.structure_search.results import load_structures
    from backend.structure_search.staging import SEARCH_SUBDIR

    store = BrowserSearchStore.from_environment()
    search = store.read(attempt_id)
    if search is None:
        raise BrowserSearchError("not_found", "No such structure search.", status_code=404)
    existing = read(attempt_id, store=store)
    if existing is not None and existing["status"] != STATUS_REVIEW:
        return existing
    fetched = read_results(attempt_id, store=store)
    if fetched is None:
        raise BrowserSearchError("no_results", "Fetch the search's results first.")
    member_planner = member_planner or _default_member_planner()
    soc_kept = soc_kept or _soc_kept
    local = store.results_dir / attempt_id / SEARCH_SUBDIR
    try:
        selection = finalists.select_finalists_from_search(str(local))
    except Exception as exc:  # noqa: BLE001 - classified for the page
        LOGGER.warning("Finalist selection failed for %s (%s).", attempt_id, type(exc).__name__)
        raise BrowserSearchError("selection_failed", "The finalists could not be selected from the fetched "
                                 "results (the structures file may be missing); fetch the results again.") from None
    members = []
    for entry in selection["finalists"]:
        folder, individual = entry["key"]
        structure = load_structures(str(local), [individual], results_folder=folder)[individual]
        planned, _plan = member_planner(structure)
        key = f"{folder}-{individual}"
        if not soc_kept(planned.structure_text, list(planned.modifiers)):
            raise BrowserSearchError("soc_dropped", f"The final static of finalist {key} would drop the spin-orbit "
                                     "coupling BMD applies to this structure; nothing was planned. Report this to "
                                     "the BMD Lab.")
        request = finalists.final_evaluation_request(structure, plan_digest=search["plan_digest"],
                                                     individual_id=individual,
                                                     search_energy_ev=None)
        members.append({
            "key": key,
            "results_folder": folder,
            "individual_id": individual,
            "relative_search_mev_per_atom": entry["relative_mev_per_atom"],
            "search_energy_ev_per_atom": entry["energy_ev_per_atom"],
            "attempt_id": finalist_attempt_id(attempt_id, key),
            "plan": {
                "structure_text": planned.structure_text,
                "structure_sha256": planned.structure_sha256,
                "plan_digest": planned.plan_digest,
                "modifiers": list(planned.modifiers),
                "removed_dispersion_triggers": list(planned.removed_dispersion_triggers),
                "core_hours": planned.core_hours,
                "cpus": planned.cpus,
                "walltime": planned.walltime,
            },
            # The search's state when its results were fetched (Q2, 28 Dec 2026: finalists may come from a
            # search that did not complete; older records have no such key).
            "origin": {**request["origin"], "search_state": fetched.get("search_state", "SEARCH_COMPLETED")},
            "state": MEMBER_TO_CALCULATE,
            "job_id": None,
            "message": "",
            "outputs": None,
        })
    now = _now()
    record = {
        "schema": RECORD_SCHEMA, "schema_version": RECORD_SCHEMA_VERSION,
        "search_attempt_id": attempt_id, "formula": search.get("formula"),
        "desired_output": finalists.FINAL_EVALUATION_DESIRED_OUTPUT,
        "selection": {key: value for key, value in selection.items() if key != "finalists"},
        "members": members, "status": STATUS_REVIEW,
        "planned_with": planned_with(attempt_id, search, store),
        # The pymatgen that read the search's structures (selection policy 1 also grouped with its
        # StructureMatcher), for the search's Methods section.
        "analysis_versions": _analysis_versions(),
        "total_core_hours": round(sum(m["plan"]["core_hours"] or 0 for m in members), 2),
        "created_at": now, "updated_at": now, "confirmed_at": None,
    }
    with store.locked():
        _write(store, record)
    return record


# ----------------------------------------------------------------- submit


def _default_execute():
    from compute_api.execution import execute_attempt

    import main

    def execute(attempt_id: str, request):
        return execute_attempt(planner=main.plan_calculation_request, principal=PRINCIPAL,
                               attempt_id=attempt_id, request=request)

    return execute


def execution_request(member: dict):
    from backend.structure_search.finalists import FINAL_EVALUATION_DESIRED_OUTPUT
    from compute_api.schemas import ExecutionRequest, PlanRequest

    return ExecutionRequest(
        plan=PlanRequest(structure_format="poscar", structure_text=member["plan"]["structure_text"],
                         desired_output=FINAL_EVALUATION_DESIRED_OUTPUT, custom_workflow=None, resources={}),
        expected_plan_digest=member["plan"]["plan_digest"],
        submit=True,
        labels={"campaign": CAMPAIGN_LABEL, "cell": member["key"]},
    )


def confirm(attempt_id: str, *, acknowledged: bool) -> dict:
    """The user's go for the finalist statics (cost shown on the page); submission follows."""

    if not execution_enabled():
        raise BrowserSearchError("execution_disabled", "Submission is switched off on this service; nothing was "
                                 "submitted.", status_code=503)
    if not acknowledged:
        raise BrowserSearchError("not_acknowledged", "Tick the box to confirm the finalist statics and their cost.")
    store = BrowserSearchStore.from_environment()

    def mutate(record: dict) -> None:
        if record["status"] != STATUS_REVIEW:
            raise BrowserSearchError("not_under_review", "These finalists are already submitted.")
        if not record["members"]:
            raise BrowserSearchError("no_finalists", "There are no finalists to submit.")
        record["status"] = STATUS_SUBMITTING
        record["confirmed_at"] = _now()

    return _update(store, attempt_id, mutate)


def submit_members(attempt_id: str, *, execute: Callable | None = None) -> dict:
    """Submit every finalist still to calculate, one at a time (idempotent attempt IDs; no automatic retry)."""

    store = BrowserSearchStore.from_environment()
    execute = execute or _default_execute()
    record = read(attempt_id, store=store)
    # bmd-criterion: none - BMD's own submission/lifecycle state machine: which step comes next; judges no result
    if record is None or record["status"] != STATUS_SUBMITTING:
        raise BrowserSearchError("not_submitting", "These finalists are not waiting for submission.")
    for member in record["members"]:
        if member["state"] != MEMBER_TO_CALCULATE:
            continue
        try:
            response = execute(member["attempt_id"], execution_request(member))
            update = {"state": MEMBER_SUBMITTED, "message": "",
                      "job_id": ((response or {}).get("submission") or {}).get("job_id")}
        except Exception as exc:  # noqa: BLE001 - recorded per finalist, never echoed raw
            code = getattr(exc, "code", None) or type(exc).__name__
            message = getattr(exc, "message", None) or "The submission failed."
            update = {"state": MEMBER_SUBMIT_FAILED, "message": f"{message} ({code})"}

        def apply(stored: dict, key=member["key"], update=update) -> None:
            for stored_member in stored["members"]:
                if stored_member["key"] == key:
                    stored_member.update(update)

        record = _update(store, attempt_id, apply)

    def finish(stored: dict) -> None:
        if stored["status"] == STATUS_SUBMITTING:
            stored["status"] = STATUS_RUNNING

    return _update(store, attempt_id, finish)


def start_submission(attempt_id: str, **kwargs) -> bool:
    with _THREADS_LOCK:
        thread = _THREADS.get(attempt_id)
        if thread is not None and thread.is_alive():
            return False

        def run() -> None:
            try:
                submit_members(attempt_id, **kwargs)
            except Exception:  # noqa: BLE001 - recorded on the members
                LOGGER.exception("Finalist submission for %s stopped.", attempt_id)

        thread = threading.Thread(target=run, name=f"finalists-{attempt_id[:8]}", daemon=True)
        _THREADS[attempt_id] = thread
        thread.start()
        return True


def submission_running(attempt_id: str) -> bool:
    with _THREADS_LOCK:
        thread = _THREADS.get(attempt_id)
        return thread is not None and thread.is_alive()


# ---------------------------------------------------------------- refresh


def _default_lookup(attempt_id: str) -> dict:
    from compute_api.execution import lookup_attempt

    return lookup_attempt(principal=PRINCIPAL, attempt_id=attempt_id)


def _default_output_dir(member: dict) -> str | None:
    from backend.results import results_location_from_submission_spec
    from backend.structure_search.finalists import FINAL_EVALUATION_DESIRED_OUTPUT
    from compute_api.ledger import AttemptLedger

    import main

    ledger_record = AttemptLedger.from_environment().read(member["attempt_id"])
    if ledger_record is None:
        return None
    plan = main.plan_calculation_request(structure_text=member["plan"]["structure_text"], fmt="poscar",
                                         desired_output=FINAL_EVALUATION_DESIRED_OUTPUT,
                                         timestamp=ledger_record["run_timestamp"],
                                         submission_attempt_id=member["attempt_id"])
    return results_location_from_submission_spec(plan.submission_spec).get("output_dir") or None


def _read_text(runner, output_dir: str, name: str) -> str | None:
    """``name`` (or ``name.gz``) read whole, or None when neither exists. OSZICAR and OUTCAR are VASP
    outputs and are never capped (R20, 28 Dec 2026; up to v1.11.0, feb3628, 64 MiB). Any other
    failure to read raises ``ContainedReadError``."""

    from backend.secure_remote_read import ContainedReadError

    for candidate, packed in ((name, False), (f"{name}.gz", True)):
        try:
            data = runner.read_contained_file(output_dir, [candidate], max_bytes=None)
        except ContainedReadError as exc:
            if exc.code == "missing":
                continue
            raise
        return (gzip.decompress(data) if packed else data).decode("utf-8", "replace")
    return None


def _default_moment_check(output_dir: str, natoms: int) -> dict:
    from backend.remote_runtime import connected_remote_runner, default_connection_profile
    from backend.structure_search.finalists import soc_moment_check
    from compute_api import execution

    from backend.secure_remote_read import ContainedReadError

    try:
        with connected_remote_runner(profile=default_connection_profile(),
                                     runner_factory=execution.RUNNER_FACTORY) as runner:
            oszicar = _read_text(runner, output_dir, "OSZICAR")
            outcar = _read_text(runner, output_dir, "OUTCAR")
            incar = _read_text(runner, output_dir, "INCAR")
    except ContainedReadError as exc:
        # Not "missing": the file is there but was not read this time.
        return {"status": "not_reported", "reason": f"the static's outputs could not be read on POWER ({exc.code}); "
                                                     "refresh again"}
    if oszicar is None:
        return {"status": "not_reported", "reason": "no OSZICAR in the static's output directory"}
    return soc_moment_check(oszicar, outcar, natoms=natoms, incar_text=incar)


def _default_read_outputs(output_dirs: list[str]) -> dict[str, dict]:
    from compute_api import execution
    from phase_diagram.service import read_outputs_on_power

    return read_outputs_on_power(output_dirs, runner_factory=execution.RUNNER_FACTORY)


def refresh(attempt_id: str, *, lookup: Callable | None = None, output_dir_for: Callable | None = None,
            read_outputs: Callable | None = None, moment_check: Callable | None = None) -> dict:
    """Update every submitted finalist from POWER (read-only) and rank the finished ones."""

    lookup = lookup or _default_lookup
    output_dir_for = output_dir_for or _default_output_dir
    read_outputs = read_outputs or _default_read_outputs
    moment_check = moment_check or _default_moment_check
    store = BrowserSearchStore.from_environment()
    record = read(attempt_id, store=store)
    if record is None:
        raise BrowserSearchError("no_finalists", "No finalists have been selected for this search.")
    if record["status"] not in (STATUS_RUNNING, STATUS_COMPLETE):
        return record
    updates: dict[str, dict] = {}
    to_read: dict[str, str] = {}
    for member in record["members"]:
        # bmd-criterion: none - BMD's own submission/lifecycle state machine: which step comes next; judges no result
        if member["state"] != MEMBER_SUBMITTED or member.get("outputs"):
            continue
        try:
            response = lookup(member["attempt_id"])
        except Exception as exc:  # noqa: BLE001
            updates[member["key"]] = {"message": getattr(exc, "message", None) or "Status not available; refresh later."}
            continue
        scheduler = (response or {}).get("scheduler") or {}
        update = {"scheduler": {key: scheduler.get(key) for key in ("summary", "state", "elapsed", "checked_at")},
                  "job_id": ((response or {}).get("submission") or {}).get("job_id") or member.get("job_id"),
                  "message": ""}
        if scheduler.get("terminal"):
            output_dir = member.get("output_dir") or output_dir_for(member)
            update["output_dir"] = output_dir
            if output_dir:
                to_read[member["key"]] = output_dir
        updates[member["key"]] = update
    if to_read:
        outputs = read_outputs(list(to_read.values()))
        for key, output_dir in to_read.items():
            item = outputs.get(output_dir) or {}
            if item.get("error") or item.get("final_energy_ev") is None:
                updates[key]["message"] = item.get("error") or "No final energy yet."
                continue
            parameters = item.get("parameters") or {}
            result = {
                "final_energy_ev": item["final_energy_ev"],
                "natoms": item.get("natoms"),
                "energy_ev_per_atom": round(item["final_energy_ev"] / item["natoms"], 6) if item.get("natoms") else None,
                "electronic_converged": item.get("electronic_converged"),
                "dispersion_absent": parameters.get("IVDW") in (None, 0),
                "soc": bool(parameters.get("LSORBIT")),
            }
            if result["soc"]:
                result["soc_moment_check"] = moment_check(output_dir, int(item.get("natoms") or 1))
            updates[key]["outputs"] = result

    def apply(stored: dict) -> None:
        for member in stored["members"]:
            member.update(updates.get(member["key"], {}))
        finished = [m for m in stored["members"] if (m.get("outputs") or {}).get("energy_ev_per_atom") is not None]
        if finished:
            lowest = min(m["outputs"]["energy_ev_per_atom"] for m in finished)
            for member in finished:
                member["outputs"]["relative_mev_per_atom"] = round(
                    (member["outputs"]["energy_ev_per_atom"] - lowest) * 1000.0, 3)
        # bmd-criterion: none - BMD's own submission/lifecycle state machine: which step comes next; judges no result
        pending = [m for m in stored["members"] if m["state"] == MEMBER_SUBMITTED and not m.get("outputs")]
        if stored["status"] == STATUS_RUNNING and not pending:
            stored["status"] = STATUS_COMPLETE

    return _update(store, attempt_id, apply)


def view(attempt_id: str) -> dict | None:
    record = read(attempt_id)
    if record is None:
        return None
    ranked = sorted((m for m in record["members"] if (m.get("outputs") or {}).get("energy_ev_per_atom") is not None),
                    key=lambda m: m["outputs"]["energy_ev_per_atom"])
    return {**record, "submitting": submission_running(attempt_id), "ranked": ranked,
            "can_resume": record["status"] == STATUS_SUBMITTING and not submission_running(attempt_id)}


__all__ = [
    "CAMPAIGN_LABEL", "confirm", "execution_request", "finalist_attempt_id", "planned_with", "read", "refresh",
    "select",
    "start_submission", "submission_running", "submit_members", "view",
]
