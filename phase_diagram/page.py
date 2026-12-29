"""Template contexts for the Phase diagram pages (no remote work here)."""

from __future__ import annotations

from typing import Any

from phase_diagram import service
from phase_diagram.groups import GroupStoreUnavailable
from phase_diagram.mp_source import NOT_CONFIGURED_MESSAGE, NOT_CONFIGURED_SUGGESTION, configuration_problem

PHASE_DIAGRAM_OUTPUT = "phase_diagram"

STATE_LABELS = {
    service.MEMBER_CANNOT_PLAN: "Cannot be planned",
    service.MEMBER_TO_CALCULATE: "Will calculate",
    service.MEMBER_REUSE: "Reuse",
    service.MEMBER_SUBMITTED: "Submitted",
    service.MEMBER_SUBMIT_FAILED: "Submission failed",
    service.MEMBER_SUCCESS: "Finished",
    service.MEMBER_FAILURE: "Failed",
}


def mp_status(environ=None) -> dict:
    problem = configuration_problem(environ)
    return {
        "configured": problem is None,
        "message": NOT_CONFIGURED_MESSAGE if problem else "",
        "suggestion": NOT_CONFIGURED_SUGGESTION if problem else "",
    }


def start_context(*, job_id: str = "", error: dict | None = None, environ=None) -> dict:
    try:
        recent = service.list_groups()
    except (service.PhaseDiagramError, GroupStoreUnavailable):
        recent = []
    return {
        "view": "start",
        "job_id": job_id,
        "error": error,
        "mp": mp_status(environ),
        "recent": [
            {
                "group_id": record["group_id"],
                "formula": (record.get("source_run") or {}).get("formula"),
                "system": "-".join(record.get("elements") or []),
                "status": record.get("status"),
                "created_at": record.get("created_at"),
            }
            for record in recent
        ],
        "methods": service.methods_text(),
    }


def dispersion_text(applied: bool) -> str:
    return "with DFT-D3" if applied else "without DFT-D3"


def _provenance(member: dict) -> str:
    source = member.get("source") or {}
    if source.get("kind") == "bmd_run":
        d3 = dispersion_text(bool(source.get("d3_in_relaxation")))
        return f"BMD job {source.get('job_id')} ({source.get('desired_output')}), relaxed {d3}; geometry used as-is"
    parts = [
        f"{source.get('material_id')}",
        f"MP database {source.get('database_version') or 'version not reported'}",
        f"MP geometry calc type: {source.get('calc_type') or 'not available'}",
    ]
    if source.get("structure_functional"):
        parts.append(f"MP geometry functional: {source['structure_functional']}")
    if source.get("merged_ids"):  # groups recorded under selection policy 1 (up to v1.11.0, feb3628)
        parts.append("duplicates merged: " + ", ".join(source["merged_ids"]))
    if source.get("added_by_safeguard"):
        parts.append("added so the element has a reference")
    return "; ".join(parts)


def _member_row(member: dict) -> dict[str, Any]:
    plan = member.get("plan") or {}
    source = member.get("source") or {}
    removed = plan.get("removed_dispersion_triggers") or []
    treatments = ["Spin Polarised"]
    if plan.get("dft_u"):
        treatments.append("+U")
    if "soc" in (plan.get("modifiers") or []):
        treatments.append("SOC")
    scheduler = member.get("scheduler") or {}
    return {
        "key": member["key"],
        "formula": member["formula"],
        "spacegroup": source.get("spacegroup") or "",
        "natoms": member["natoms"],
        "source_kind": source.get("kind"),
        "e_above_hull": source.get("energy_above_hull_ev_per_atom"),
        "rank": source.get("rank"),
        "provenance": _provenance(member),
        "treatments": ", ".join(treatments),
        "d3_text": f"DFT-D3 trigger removed ({', '.join(removed)})" if removed else "",
        "state": member["state"],
        "state_label": STATE_LABELS.get(member["state"], member["state"]),
        "reused_from": member.get("reused_from"),
        "core_hours": plan.get("core_hours") if member["state"] == service.MEMBER_TO_CALCULATE else None,
        "message": member.get("message") or "",
        "job_id": member.get("job_id"),
        "scheduler_state": scheduler.get("state") or "",
    }


def group_context(record: dict, *, error: dict | None = None) -> dict:
    rows = [_member_row(member) for member in record["members"]]
    new_hours = [row["core_hours"] for row in rows if row["core_hours"] is not None]
    to_calculate = sum(1 for row in rows if row["state"] == service.MEMBER_TO_CALCULATE)
    hull = None
    if record["status"] == service.STATUS_COMPLETE:
        hull = service.hull_for_group(record)
    mp = record.get("materials_project") or {}
    return {
        "view": "group",
        "error": error,
        "group_id": record["group_id"],
        "status": record["status"],
        "elements": record["elements"],
        "system": "-".join(record["elements"]),
        "source_run": record["source_run"],
        "source_dispersion_text": dispersion_text(bool(record["source_run"].get("d3_in_relaxation"))),
        "rows": rows,
        "to_calculate": to_calculate,
        "reused": sum(1 for row in rows if row["state"] == service.MEMBER_REUSE),
        "cannot_plan": sum(1 for row in rows if row["state"] == service.MEMBER_CANNOT_PLAN),
        "total_core_hours": round(sum(new_hours), 1) if new_hours else None,
        "mp": mp,
        "hull": hull,
        "methods": service.methods_text(),
        "gas_label": service.has_gas_element(record["elements"]),
        "submission_running": service.submission_running(record["group_id"]),
        "created_at": record.get("created_at"),
        "updated_at": record.get("updated_at"),
    }


__all__ = ["PHASE_DIAGRAM_OUTPUT", "group_context", "mp_status", "start_context"]
