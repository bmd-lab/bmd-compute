"""Plan one phase-diagram static through BMD Compute's own planner.

Every member is planned with ``main.plan_calculation_request`` and the hidden
``phase_diagram_static`` Desired Output, exactly as a machine-API calculation,
then checked by ``check_plan`` before it may be offered or submitted:

* it is the r2SCAN standard's static (``METAGGA = R2SCAN``, ``MP24StaticMaker``)
  with MP24's k-point rule: ``KSPACING`` 0.22 (a static with no previous job)
  and no KPOINTS file (recipe policy 2; v1.11.0 required BMD's static k-point
  rule ``bmd_compute.static_kpoints/1`` on a PBE static);
* it carries no +U (``LDAU``) (r2SCAN spec section 5: "r2SCAN standard runs
  carry no +U");
* it is spin-polarised (``ISPIN = 2``) and carries no dispersion correction
  (no dispersion modifier, no ``IVDW``);
* its automatic-treatment record carries the phase-diagram recipe policy.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from typing import Any, Callable

from backend.calculations.phase_diagram_recipe import POLICY, POLICY_ID, POLICY_VERSION, RECIPE

from backend.calculations.r2scan_standard import KSPACING_UNKNOWN_GAP

# MP24's k-point rule for a static with no previous job (r2SCAN spec section 5).
REQUIRED_KSPACING = KSPACING_UNKNOWN_GAP
REQUIRED_KPOINT_RULE = f"MP24 auto_kspacing: KSPACING {REQUIRED_KSPACING}, no KPOINTS file"
_KSPACING_TOLERANCE = 1e-9
REQUIRED_POTCAR_FUNCTIONAL = "PBE_64"


class PlanGuardError(ValueError):
    """A phase-diagram plan failed its own checks and is refused."""


@dataclass
class MemberPlan:
    structure_text: str
    structure_sha256: str
    plan_digest: str
    settings_key: str
    core_hours: float | None
    cpus: int | None
    walltime: str | None
    potcar_functional: str | None
    modifiers: list[str]
    dft_u: dict | None
    removed_dispersion_triggers: list[str]


def structure_text(structure) -> str:
    from pymatgen.io.vasp import Poscar

    return Poscar(structure).get_str()


def _default_planner():
    import main

    return main.plan_calculation_request


def _final_preview(plan):
    from compute_api.projection import plan_stage_previews

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        previews = plan_stage_previews(plan)
    return previews, previews[-1]


def check_plan(plan, previews=None) -> dict:
    """Refuse a plan that is not a valid phase-diagram static; return its recipe record."""

    from backend.calculations.models import Modifier, StageType
    from backend.calculations.phase_diagram_recipe import recipe_record_from_flow_spec, stage_has_dispersion

    if previews is None:
        previews, final = _final_preview(plan)
    else:
        final = previews[-1]
    stages = list(plan.workflow_spec.stages)
    if plan.workflow_spec.recipe != RECIPE or len(stages) != 1 or stages[0].stage_type is not StageType.STATIC:
        raise PlanGuardError("The plan is not a phase-diagram static.")
    if any(stage_has_dispersion(stage) for stage in stages):
        raise PlanGuardError("The plan carries a dispersion correction.")
    if any(Modifier.SPIN_POLARIZED not in stage.modifiers for stage in stages):
        raise PlanGuardError("The plan is not spin-polarised.")
    incar = dict(final["input_set"].incar)
    if not incar_is_spin_polarised(incar):
        raise PlanGuardError("The generated INCAR is not spin-polarised.")
    if incar.get("IVDW") not in (None, 0):
        raise PlanGuardError("The generated INCAR sets IVDW.")
    if str(incar.get("METAGGA") or "").strip().upper() != "R2SCAN" or incar.get("LHFCALC"):
        raise PlanGuardError("The generated INCAR is not the r2SCAN standard's static.")
    if incar.get("LDAU"):
        raise PlanGuardError("The generated INCAR sets +U (LDAU); r2SCAN standard runs carry no +U.")
    kspacing = incar.get("KSPACING")
    if (
        # bmd-criterion: none - input validation or input generation before any VASP run; judges no result
        final["input_set"].kpoints is not None
        or not isinstance(kspacing, (int, float))
        or abs(float(kspacing) - REQUIRED_KSPACING) > _KSPACING_TOLERANCE
    ):
        raise PlanGuardError(
            f"The static does not follow the k-point rule {REQUIRED_KPOINT_RULE}, "
            "so phase-diagram statics cannot be submitted."
        )
    flow_spec = plan.submission_spec.get("flow_spec") or {}
    record = recipe_record_from_flow_spec(flow_spec)
    if not record or record.get("policy_id") != POLICY_ID or record.get("policy_version") != POLICY_VERSION:
        raise PlanGuardError("The plan does not record the phase-diagram recipe policy.")
    if flow_spec.get("potcar_functional") != REQUIRED_POTCAR_FUNCTIONAL:
        raise PlanGuardError(f"The plan does not use the {REQUIRED_POTCAR_FUNCTIONAL} POTCARs.")
    return record


def incar_is_spin_polarised(incar: dict) -> bool:
    """ISPIN = 2, or a noncollinear (SOC) static with non-zero starting moments.

    BMD's SOC statics run ``vasp_ncl``: no ISPIN is written, and a Spin
    Polarised stage gets vector starting moments instead of zero vectors
    (``docs/methodology.md`` section 6).
    """

    try:
        if int(incar.get("ISPIN") or 1) == 2:
            return True
    except (TypeError, ValueError):
        return False
    if not incar.get("LNONCOLLINEAR") and not incar.get("LSORBIT"):
        return False
    moments = incar.get("MAGMOM") or []
    for moment in moments:
        values = moment if isinstance(moment, (list, tuple)) else [moment]
        if any(abs(float(value)) > 0 for value in values):
            return True
    return False


def settings_key(plan) -> str:
    """What must agree, besides the structure, for a static to be reused."""

    stages = [stage.to_dict() for stage in plan.workflow_spec.stages]
    for stage in stages:
        stage.pop("label", None)
    material = {
        "policy": POLICY,
        "stages": stages,
        "potcar_functional": (plan.submission_spec.get("flow_spec") or {}).get("potcar_functional"),
        "kpoint_rule": REQUIRED_KPOINT_RULE,
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def core_hours(submission_spec: dict) -> tuple[float | None, int | None, str | None]:
    resources = submission_spec.get("resources") or {}
    cpus = resources.get("ntasks")
    selection = (submission_spec.get("flow_spec") or {}).get("resource_selection") or {}
    seconds = (selection.get("walltime_estimate") or {}).get("estimated_seconds")
    hours = None
    if cpus and seconds:
        hours = round(float(seconds) * int(cpus) / 3600.0, 2)
    return hours, (int(cpus) if cpus else None), resources.get("walltime")


def plan_member(structure, *, planner: Callable | None = None) -> tuple[MemberPlan, Any]:
    from compute_api.plan_digest import compute_plan_digest

    planner = planner or _default_planner()
    text = structure_text(structure)
    plan = planner(structure_text=text, fmt="poscar", desired_output=RECIPE)
    previews, _final = _final_preview(plan)
    record = check_plan(plan, previews)
    digest = compute_plan_digest(
        structure=plan.structure,
        submission_spec=plan.submission_spec,
        stage_previews=previews,
    )
    hours, cpus, walltime = core_hours(plan.submission_spec)
    stage = plan.workflow_spec.stages[-1]
    member = MemberPlan(
        structure_text=text,
        structure_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        plan_digest=digest,
        settings_key=settings_key(plan),
        core_hours=hours,
        cpus=cpus,
        walltime=walltime,
        potcar_functional=(plan.submission_spec.get("flow_spec") or {}).get("potcar_functional"),
        modifiers=sorted(modifier.value for modifier in stage.modifiers),
        dft_u=dict(stage.options.get("dft_u") or {}) or None,
        removed_dispersion_triggers=list((record.get("dispersion") or {}).get("removed_triggers") or []),
    )
    return member, plan


__all__ = [
    "MemberPlan",
    "PlanGuardError",
    "REQUIRED_KPOINT_RULE",
    "REQUIRED_KSPACING",
    "REQUIRED_POTCAR_FUNCTIONAL",
    "check_plan",
    "incar_is_spin_polarised",
    "core_hours",
    "plan_member",
    "settings_key",
    "structure_text",
]
