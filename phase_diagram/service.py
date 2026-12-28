"""The phase-diagram workflow: review, submit, track and build the hull.

1. ``create_group``: from a finished BMD relaxation (``source_run``), fetch the
   Materials Project experimental phases (``mp_source``), select up to 30
   (``selection``), plan one static per member (``planning``), find statics
   that can be reused from earlier groups, and store the group for review.
2. ``submit_group``: on the user's confirmation, submit each new static
   through the machine-API execution path (``compute_api.execution``) with a
   deterministic attempt ID (group ID + structure hash), so a retry never
   submits twice. Runs in a background thread; the record shows progress.
3. ``refresh_group``: look up each attempt (``lookup_attempt``); once every
   member has finished or failed, read the finished statics on POWER
   (read-only, ``remote_read``) and store their energies.
4. ``hull_for_group``: the compatibility check and the convex hull (#100's
   code) over the group's members only.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from backend.calculations.phase_diagram_recipe import (
    LAB_DECISION,
    LEVEL_OF_THEORY,
    POLICY,
    RECIPE,
)
from phase_diagram import groups as groups_module
from phase_diagram.groups import GROUP_SCHEMA, GROUP_SCHEMA_VERSION, PRINCIPAL, GroupStore
from phase_diagram.mp_source import fetch_experimental_phases, require_configured, structure_functional
from phase_diagram.planning import plan_member
from phase_diagram.selection import MAX_MP_PHASES, select_phases
from phase_diagram.source_run import load_source_run

LOGGER = logging.getLogger(__name__)

GAS_ELEMENTS = frozenset({"O", "N", "H", "F", "Cl"})
# r2SCAN spec section 5: only the facts until a statement about r2SCAN's
# binding of the gas molecules has a verified citation (v1.11.0 stated PBE's
# O2 overbinding).
GAS_LABEL = (
    "r2SCAN single points, no corrections. Gas-element references are experimental "
    "solid phases at the geometries Materials Project serves. No dispersion "
    "correction is applied, so the binding between molecules or layers is missing "
    "from these references."
)

STATUS_REVIEW = "review"
STATUS_SUBMITTING = "submitting"
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_CANCELLED = "cancelled"

MEMBER_CANNOT_PLAN = "cannot_plan"
MEMBER_TO_CALCULATE = "to_calculate"
MEMBER_REUSE = "reuse"
MEMBER_SUBMITTED = "submitted"
MEMBER_SUBMIT_FAILED = "submit_failed"
MEMBER_SUCCESS = "success"
MEMBER_FAILURE = "failure"
TERMINAL_MEMBER_STATES = frozenset({MEMBER_CANNOT_PLAN, MEMBER_SUBMIT_FAILED, MEMBER_SUCCESS, MEMBER_FAILURE})

ATTEMPT_NAMESPACE = uuid.UUID("5d0f5a0e-6f1e-4a52-9a0e-2b7c0d3f9a11")
READ_TIMEOUT_S = 300
STDOUT_MAX_BYTES = 16 * 1024 * 1024
JSON_START = "__BMD_PHASE_DIAGRAM_JSON_START__"
JSON_END = "__BMD_PHASE_DIAGRAM_JSON_END__"

_THREADS: dict[str, threading.Thread] = {}
_THREADS_LOCK = threading.Lock()


class PhaseDiagramError(RuntimeError):
    def __init__(self, message: str, suggestion: str = ""):
        super().__init__(message)
        self.message = message
        self.suggestion = suggestion


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _store(store: GroupStore | None) -> GroupStore:
    if store is not None:
        return store
    try:
        return GroupStore.from_environment()
    except groups_module.GroupStoreUnavailable:
        raise PhaseDiagramError(
            "Phase diagram needs the machine-execution state directory, which is not configured on this service.",
            "An administrator must configure BMD_API_STATE_DIR.",
        ) from None


def attempt_id_for(group_id: str, structure_sha256: str) -> str:
    return str(uuid.uuid5(ATTEMPT_NAMESPACE, f"{group_id}:{structure_sha256}"))


# ------------------------------------------------------------------ create


def _member_record(key: str, source: dict, structure) -> dict:
    return {
        "key": key,
        "source": source,
        "formula": structure.composition.reduced_formula,
        "composition": {el.symbol: float(amount) for el, amount in structure.composition.items()},
        "natoms": len(structure),
        "state": MEMBER_TO_CALCULATE,
        "message": "",
        "plan": None,
        "attempt_id": None,
        "reused_from": None,
        "job_id": None,
        "output_dir": None,
        "outputs": None,
    }


def _spacegroup(structure) -> str:
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        return SpacegroupAnalyzer(structure).get_space_group_symbol()
    except Exception:  # noqa: BLE001
        return ""


def _structure_from_text(text: str):
    from pymatgen.io.vasp import Poscar

    return Poscar.from_str(text).structure


def _find_reuse(store: GroupStore, member: dict, structure, *, exclude_group: str) -> dict | None:
    """An earlier phase-diagram static of the same settings on a matching structure."""

    from pymatgen.analysis.structure_matcher import StructureMatcher

    matcher = StructureMatcher()
    plan = member["plan"]
    for record in store.records():
        if record.get("group_id") == exclude_group:
            continue
        for other in record.get("members") or []:
            other_plan = other.get("plan") or {}
            if (
                other.get("attempt_id")
                and other.get("state") in {MEMBER_SUBMITTED, MEMBER_SUCCESS}
                and other_plan.get("settings_key") == plan["settings_key"]
                and other.get("formula") == member["formula"]
            ):
                try:
                    if matcher.fit(structure, _structure_from_text(other_plan["structure_text"])):
                        return {"group_id": record["group_id"], "member_key": other["key"], "other": other}
                except Exception:  # noqa: BLE001
                    continue
    return None


def create_group(
    job_id: str,
    *,
    store: GroupStore | None = None,
    load_source: Callable | None = None,
    mp_fetch: Callable | None = None,
    planner: Callable | None = None,
    environ=None,
) -> str:
    """Build the review for a phase diagram; return the new group ID.

    Raises ``MaterialsProjectNotConfigured``/``MaterialsProjectRequestFailed``,
    ``LockedError``, ``SelectionError`` or ``PhaseDiagramError``; nothing is
    submitted here.
    """

    if mp_fetch is None:
        require_configured(environ)
    store = _store(store)
    source = (load_source or load_source_run)(job_id)
    mp = fetch_experimental_phases(source.elements, fetch=mp_fetch, environ=environ)
    selection = select_phases(source.elements, mp["candidates"], target_structure=source.structure)

    group_id = str(uuid.uuid4())
    members = [
        _member_record(
            "bmd",
            {
                "kind": "bmd_run",
                "job_id": source.job_id,
                "desired_output": source.recipe,
                "d3_in_relaxation": source.d3_in_relaxation,
                "geometry": "BMD r2SCAN-relaxed structure, used as-is",
                "contcar_path": source.contcar_path,
                "spacegroup": _spacegroup(source.structure),
            },
            source.structure,
        )
    ]
    structures = {"bmd": source.structure}
    for rank, candidate in enumerate(selection.selected, start=1):
        key = f"mp{rank:02d}"
        members.append(
            _member_record(
                key,
                {
                    "kind": "materials_project",
                    "material_id": candidate.material_id,
                    "merged_ids": list(candidate.merged_ids),
                    "database_version": mp["database_version"],
                    "energy_above_hull_ev_per_atom": candidate.energy_above_hull,
                    "rank": rank,
                    "spacegroup": candidate.spacegroup,
                    "calc_type": candidate.calc_type,
                    "structure_functional": structure_functional(candidate.calc_type),
                    "geometry": "MP structure as served (MP's r2SCAN structure where MP has one), used as-is",
                    "added_by_safeguard": rank > MAX_MP_PHASES,
                },
                candidate.structure,
            )
        )
        structures[key] = candidate.structure

    for member in members:
        structure = structures[member["key"]]
        try:
            member_plan, _plan = plan_member(structure, planner=planner)
        except Exception as exc:  # noqa: BLE001 - shown on the review screen
            member["state"] = MEMBER_CANNOT_PLAN
            member["message"] = str(getattr(exc, "message", None) or exc) or type(exc).__name__
            continue
        member["plan"] = dict(member_plan.__dict__)
        member["attempt_id"] = attempt_id_for(group_id, member_plan.structure_sha256)
        reuse = _find_reuse(store, member, structure, exclude_group=group_id)
        if reuse is not None:
            other = reuse["other"]
            member["state"] = MEMBER_REUSE
            member["reused_from"] = {"group_id": reuse["group_id"], "member_key": reuse["member_key"]}
            member["attempt_id"] = other["attempt_id"]
            member["job_id"] = other.get("job_id")
            member["output_dir"] = other.get("output_dir")

    record = {
        "schema": GROUP_SCHEMA,
        "schema_version": GROUP_SCHEMA_VERSION,
        "group_id": group_id,
        "principal": PRINCIPAL,
        "status": STATUS_REVIEW,
        "created_at": _now(),
        "updated_at": _now(),
        "recipe": RECIPE,
        "recipe_policy": POLICY,
        "level_of_theory": LEVEL_OF_THEORY,
        "elements": list(source.elements),
        "source_run": {
            "job_id": source.job_id,
            "formula": source.formula,
            "desired_output": source.recipe,
            "d3_in_relaxation": source.d3_in_relaxation,
        },
        "materials_project": {
            "database_version": mp["database_version"],
            "query": {"theoretical": False, "chemsys": "every subsystem of " + "-".join(source.elements)},
            "candidates_returned": len(mp["candidates"]),
            "candidates_after_dedup": selection.candidates_after_dedup,
            "limit": MAX_MP_PHASES,
            "cutoff_ev_per_atom": selection.cutoff_ev_per_atom,
            "added_by_safeguard": list(selection.added_by_safeguard),
            "dropped_as_target": [candidate.material_id for candidate in selection.dropped_as_target],
            "left_out": [
                {
                    "material_id": candidate.material_id,
                    "formula": candidate.formula,
                    "energy_above_hull_ev_per_atom": candidate.energy_above_hull,
                    "nsites": candidate.nsites,
                }
                for candidate in selection.left_out
            ],
        },
        "members": members,
        "events": [],
    }
    if not store.create(record):
        raise PhaseDiagramError("The phase diagram could not be recorded; try again.")
    return group_id


def read_group(group_id: str, *, store: GroupStore | None = None) -> dict | None:
    return _store(store).read(group_id)


def list_groups(*, store: GroupStore | None = None, limit: int = 20) -> list[dict]:
    records = _store(store).records()
    records.sort(key=lambda record: record.get("created_at") or "", reverse=True)
    return records[:limit]


def cancel_group(group_id: str, *, store: GroupStore | None = None) -> dict:
    def mutate(record: dict) -> None:
        if record["status"] != STATUS_REVIEW:
            raise PhaseDiagramError("Only a phase diagram still under review can be cancelled.")
        record["status"] = STATUS_CANCELLED
        record["updated_at"] = _now()

    return _store(store).update(group_id, mutate)


# ------------------------------------------------------------------ submit


def _default_execute():
    from compute_api.execution import execute_attempt

    import main

    def execute(attempt_id: str, request):
        return execute_attempt(
            planner=main.plan_calculation_request,
            principal=PRINCIPAL,
            attempt_id=attempt_id,
            request=request,
        )

    return execute


def _default_output_dir(member: dict) -> str | None:
    """The static's result directory, from the attempt's own run timestamp."""

    from backend.results import results_location_from_submission_spec
    from compute_api.ledger import AttemptLedger

    import main

    ledger_record = AttemptLedger.from_environment().read(member["attempt_id"])
    if ledger_record is None:
        return None
    plan = main.plan_calculation_request(
        structure_text=member["plan"]["structure_text"],
        fmt="poscar",
        desired_output=RECIPE,
        timestamp=ledger_record["run_timestamp"],
        submission_attempt_id=member["attempt_id"],
    )
    return results_location_from_submission_spec(plan.submission_spec).get("output_dir") or None


def execution_request(member: dict):
    from compute_api.schemas import ExecutionRequest, PlanRequest

    return ExecutionRequest(
        plan=PlanRequest(
            structure_format="poscar",
            structure_text=member["plan"]["structure_text"],
            desired_output=RECIPE,
            custom_workflow=None,
            resources={},
        ),
        expected_plan_digest=member["plan"]["plan_digest"],
        submit=True,
        labels={"campaign": "phase_diagram", "cell": member["key"]},
    )


def confirm_group(group_id: str, *, store: GroupStore | None = None) -> dict:
    """Mark the reviewed group confirmed (the user's go); submission follows."""

    def mutate(record: dict) -> None:
        if record["status"] != STATUS_REVIEW:
            raise PhaseDiagramError("This phase diagram is not under review (already submitted or cancelled).")
        record["status"] = STATUS_SUBMITTING
        record["confirmed_at"] = _now()
        record["updated_at"] = _now()

    return _store(store).update(group_id, mutate)


def submit_group(
    group_id: str,
    *,
    store: GroupStore | None = None,
    execute: Callable | None = None,
    output_dir_for: Callable | None = None,
) -> dict:
    """Submit every member still to calculate (idempotent; one at a time)."""

    store = _store(store)
    execute = execute or _default_execute()
    output_dir_for = output_dir_for or _default_output_dir
    record = store.read(group_id)
    if record is None or record["status"] != STATUS_SUBMITTING:
        raise PhaseDiagramError("This phase diagram is not waiting for submission.")
    for member in record["members"]:
        if member["state"] != MEMBER_TO_CALCULATE:
            continue
        update: dict[str, Any]
        try:
            response = execute(member["attempt_id"], execution_request(member))
            update = {
                "state": MEMBER_SUBMITTED,
                "job_id": ((response or {}).get("submission") or {}).get("job_id"),
                "message": "",
            }
            try:
                update["output_dir"] = output_dir_for(member)
            except Exception:  # noqa: BLE001 - found again at refresh
                LOGGER.exception("Phase-diagram output directory lookup failed.")
        except Exception as exc:  # noqa: BLE001 - recorded per member, never echoed raw
            code = getattr(exc, "code", None) or type(exc).__name__
            message = getattr(exc, "message", None) or "The submission failed."
            update = {"state": MEMBER_SUBMIT_FAILED, "message": f"{message} ({code})"}

        def mutate(stored: dict, key=member["key"], update=update) -> None:
            for stored_member in stored["members"]:
                if stored_member["key"] == key:
                    stored_member.update(update)
            stored["updated_at"] = _now()

        record = store.update(group_id, mutate)

    def finish(stored: dict) -> None:
        if stored["status"] == STATUS_SUBMITTING:
            stored["status"] = STATUS_RUNNING
            stored["updated_at"] = _now()

    return store.update(group_id, finish)


def start_submission(group_id: str, **kwargs) -> bool:
    """Run ``submit_group`` in a background thread; False if one is running."""

    with _THREADS_LOCK:
        thread = _THREADS.get(group_id)
        if thread is not None and thread.is_alive():
            return False

        def run() -> None:
            try:
                submit_group(group_id, **kwargs)
            except Exception:  # noqa: BLE001
                LOGGER.exception("Phase-diagram submission failed.")

        thread = threading.Thread(target=run, name=f"phase-diagram-{group_id}", daemon=True)
        _THREADS[group_id] = thread
        thread.start()
        return True


def submission_running(group_id: str) -> bool:
    with _THREADS_LOCK:
        thread = _THREADS.get(group_id)
        return thread is not None and thread.is_alive()


# ----------------------------------------------------------------- refresh


def _default_lookup():
    from compute_api.execution import lookup_attempt

    def lookup(attempt_id: str) -> dict:
        return lookup_attempt(principal=PRINCIPAL, attempt_id=attempt_id)

    return lookup


def _remote_source(output_dirs: list[str]) -> str:
    module_source = Path(__file__).with_name("remote_read.py").read_text(encoding="utf-8")
    return (
        module_source
        + "\n\nif __name__ == '__main__':\n"
        + "    import json as _json\n"
        + f"    _result = read_static_outputs(_json.loads({json.dumps(output_dirs)!r}))\n"
        + f"    print({JSON_START!r})\n"
        + "    print(_json.dumps(_result, separators=(',', ':'), allow_nan=False))\n"
        + f"    print({JSON_END!r})\n"
    )


def read_outputs_on_power(output_dirs: list[str], *, runner_factory=None) -> dict[str, dict]:
    """Read the finished statics (read-only, one SSH connection, one run_python)."""

    from backend.config import DEFAULT_REMOTE_PYTHON
    from backend.remote_runtime import connected_remote_runner, default_connection_profile

    if not output_dirs:
        return {}
    with connected_remote_runner(profile=default_connection_profile(), runner_factory=runner_factory) as runner:
        result = runner.run_python(
            _remote_source(output_dirs),
            python=DEFAULT_REMOTE_PYTHON,
            check=False,
            timeout_s=READ_TIMEOUT_S,
        )
    if not result.ok:
        raise PhaseDiagramError("Reading the finished statics on POWER failed; refresh again later.")
    stdout = result.stdout or ""
    if len(stdout.encode("utf-8")) > STDOUT_MAX_BYTES:
        raise PhaseDiagramError("Reading the finished statics returned an unexpectedly large payload.")
    start = stdout.find(JSON_START)
    end = stdout.find(JSON_END, start + 1)
    if start < 0 or end < 0:
        raise PhaseDiagramError("Reading the finished statics returned no result.")
    payload = json.loads(stdout[start + len(JSON_START):end].strip())
    return {
        item.get("output_dir"): item
        for item in payload.get("outputs") or []
        if isinstance(item, dict)
    }


def refresh_group(
    group_id: str,
    *,
    store: GroupStore | None = None,
    lookup: Callable | None = None,
    read_outputs: Callable | None = None,
    output_dir_for: Callable | None = None,
) -> dict:
    store = _store(store)
    lookup = lookup or _default_lookup()
    read_outputs = read_outputs or read_outputs_on_power
    output_dir_for = output_dir_for or _default_output_dir
    record = store.read(group_id)
    if record is None:
        raise PhaseDiagramError("No such phase diagram.")
    if record["status"] not in {STATUS_RUNNING, STATUS_COMPLETE}:
        return record

    updates: dict[str, dict] = {}
    for member in record["members"]:
        if member["state"] not in {MEMBER_SUBMITTED, MEMBER_REUSE} or member.get("outputs") is not None:
            continue
        try:
            response = lookup(member["attempt_id"])
        except Exception as exc:  # noqa: BLE001
            updates[member["key"]] = {"message": getattr(exc, "message", None) or "Status not available; refresh later."}
            continue
        scheduler = (response or {}).get("scheduler") or {}
        update = {
            "job_id": ((response or {}).get("submission") or {}).get("job_id") or member.get("job_id"),
            "scheduler": {key: scheduler.get(key) for key in ("summary", "state", "elapsed", "checked_at")},
            "message": "",
        }
        if scheduler.get("terminal"):
            update["finished"] = scheduler.get("summary")
            if not member.get("output_dir"):
                try:
                    update["output_dir"] = output_dir_for(member)
                except Exception:  # noqa: BLE001
                    LOGGER.exception("Phase-diagram output directory lookup failed.")
        updates[member["key"]] = update

    to_read = []
    for member in record["members"]:
        merged = {**member, **updates.get(member["key"], {})}
        if merged.get("finished") == "SUCCESS" and merged.get("output_dir") and merged.get("outputs") is None:
            to_read.append(merged["output_dir"])
    outputs = read_outputs(to_read) if to_read else {}

    def mutate(stored: dict) -> None:
        for stored_member in stored["members"]:
            update = updates.get(stored_member["key"])
            if update:
                stored_member.update(update)
            finished = stored_member.get("finished")
            if finished == "SUCCESS":
                found = outputs.get(stored_member.get("output_dir"))
                if found is not None:
                    stored_member["outputs"] = found
                    stored_member["state"] = MEMBER_SUCCESS
            elif finished == "FAILURE":
                stored_member["state"] = MEMBER_FAILURE
                stored_member["message"] = "The static did not finish successfully on POWER."
        if all(member["state"] in TERMINAL_MEMBER_STATES for member in stored["members"]):
            stored["status"] = STATUS_COMPLETE
        stored["updated_at"] = _now()

    return store.update(group_id, mutate)


# -------------------------------------------------------------------- hull


def hull_for_group(record: dict, *, with_plot: bool = True) -> dict:
    """Compatibility check and convex hull over the group's finished statics."""

    from phase_diagram.compatibility import RunRecord, conflict_message, select_hull_runs, treatment_conflicts
    from phase_diagram.hull import HullEntry, build_hull, refused_hull

    runs = []
    labels = {}
    for member in record["members"]:
        if member["state"] != MEMBER_SUCCESS:
            continue
        run = RunRecord(
            job_id=str(member.get("job_id") or ""),
            run_dir=str(member.get("output_dir") or ""),
            recipe=record.get("recipe_policy"),
            potcar_functional=(member.get("plan") or {}).get("potcar_functional"),
            output_dir=member.get("output_dir"),
            outputs=dict(member.get("outputs") or {}),
        )
        runs.append(run)
        labels[id(run)] = member
    on_hull, excluded = select_hull_runs(runs)

    def describe(run) -> str:
        member = labels[id(run)]
        source = member["source"]
        name = (
            f"BMD job {source.get('job_id')}"
            if source.get("kind") == "bmd_run"
            else str(source.get("material_id"))
        )
        return f"{member['formula']} ({name})"

    conflicts = treatment_conflicts(on_hull)
    entries = []
    for run in on_hull:
        member = labels[id(run)]
        source = member["source"]
        label = (
            f"BMD job {source.get('job_id')}"
            if source.get("kind") == "bmd_run"
            else str(source.get("material_id"))
        )
        entries.append(
            HullEntry(
                entry_id=member["key"],
                composition=run.composition,
                energy_ev=float(run.final_energy_ev),
                label=label,
                data={"job_id": run.job_id, "geometry_source": source.get("kind")},
            )
        )
    if conflicts:
        payload = refused_hull(
            tuple(record["elements"]),
            [conflict_message(conflict, describe) for conflict in conflicts],
        )
    else:
        payload = build_hull(tuple(record["elements"]), entries, with_plot=with_plot)
    payload["excluded"] = [
        {
            "label": (
                f"BMD job {labels[id(run)]['source'].get('job_id')}"
                if labels[id(run)]["source"].get("kind") == "bmd_run"
                else labels[id(run)]["source"].get("material_id")
            ),
            "formula": labels[id(run)]["formula"],
            "reasons": list(run.reasons),
        }
        for run in excluded
    ]
    payload["not_finished"] = [
        {
            "label": member["key"],
            "formula": member["formula"],
            "state": member["state"],
            "message": member.get("message") or "",
        }
        for member in record["members"]
        if member["state"] != MEMBER_SUCCESS
    ]
    return payload


def methods_text() -> dict:
    return {
        "level_of_theory": LEVEL_OF_THEORY,
        "justification": LAB_DECISION["justification"],
        "decided_by": LAB_DECISION["decided_by"],
        "gas_label": GAS_LABEL,
    }


def has_gas_element(elements) -> bool:
    return bool(GAS_ELEMENTS.intersection(elements))


__all__ = [
    "GAS_ELEMENTS",
    "GAS_LABEL",
    "PhaseDiagramError",
    "attempt_id_for",
    "cancel_group",
    "confirm_group",
    "create_group",
    "execution_request",
    "has_gas_element",
    "hull_for_group",
    "list_groups",
    "methods_text",
    "read_group",
    "read_outputs_on_power",
    "refresh_group",
    "start_submission",
    "submission_running",
    "submit_group",
]
