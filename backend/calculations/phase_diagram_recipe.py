"""The phase-diagram static: one spin-polarised PBE static with no dispersion.

Lee Burton's first-release phase diagram (Dec 2026) computes every hull entry
with one PBE Static Energy on an already relaxed geometry: the BMD-relaxed
compound (whose relaxation may have used DFT-D3) and Materials Project
experimental phases at their MP-relaxed geometries. Level of theory:
spin-polarised PBE single points on BMD-relaxed (possibly PBE-D3) or
MP-relaxed geometries.

The recipe is the ``energy_only`` stage shape resolved with BMD's ordinary
automatic treatments (always-on spin, +U policy, SOC rule, cutoffs,
admission, the static k-point rule), checked and changed here after the
shared resolution so that it holds whatever the general rules become:

* **Always spin-polarised (checked).** BMD's always-on spin rule
  (``spin.always_on``, method considerations policy v8) already puts the Spin
  Polarised modifier on every stage, SOC stages included, with the
  pymatgen/Materials Project default starting moments (``docs/methodology.md``
  section 6; Lee Burton, 19 Dec 2026). The recipe no longer applies spin
  itself; it refuses a plan with a stage that is not Spin Polarised.
* **Never dispersion-corrected.** Every dispersion treatment is removed from
  every stage, whichever rule triggered it (the 2D connectivity rule, a 0D
  rule, or any later one). If a dispersion setting is still present after
  that, the plan is refused.

The removed dispersion triggers and the recipe policy are recorded in the
plan's automatic-treatment record.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from backend.calculations.dispersion import DISPERSION_OPTION_KEY
from backend.calculations.models import Modifier, StageSpec
from backend.calculations.registry import CalculationValidationError

RECIPE = "phase_diagram_static"
POLICY_ID = "bmd_compute.phase_diagram_static"
POLICY_VERSION = 1
POLICY = f"{POLICY_ID}/{POLICY_VERSION}"

# Every BMD dispersion trigger is a Method Consideration with this prefix.
DISPERSION_CONSIDERATION_PREFIX = "dispersion."
DISPERSION_REFUSED_CODE = "phase_diagram_static_dispersion_present"
SPIN_REFUSED_CODE = "phase_diagram_static_not_spin_polarised"
DISPERSION_NOT_APPLICABLE_REASON = (
    "The phase-diagram static never applies a dispersion correction "
    "(plain PBE across the whole hull)."
)

LEVEL_OF_THEORY = (
    "Spin-polarised PBE single points on BMD-relaxed (possibly PBE-D3) or "
    "MP-relaxed geometries"
)
LAB_DECISION = {
    "topic": "Phase diagram, first release",
    "date": "2026-12-18",
    "decided_by": "Lee Burton",
    "rule": (
        "Every hull entry gets one PBE static at BMD settings on its already "
        "relaxed geometry (the BMD-relaxed compound as-is, Materials Project "
        "experimental phases at their MP-relaxed geometries): no DFT-D3, the "
        "static k-point rule, the Spin Polarised modifier on every entry."
    ),
    "justification": (
        "The structures are experimentally reported and were relaxed at a "
        "comparable level of theory, so relative energy errors should be small "
        "enough not to change the phase diagram. It builds on the earlier "
        "workflows rather than replacing them."
    ),
}


def is_phase_diagram_recipe(recipe: str | None) -> bool:
    return recipe == RECIPE


def stage_has_dispersion(stage: StageSpec) -> bool:
    return Modifier.DISPERSION in stage.modifiers or DISPERSION_OPTION_KEY in dict(stage.options or {})


def _without_dispersion(stage: StageSpec) -> StageSpec:
    options = {
        key: value
        for key, value in dict(stage.options or {}).items()
        if key != DISPERSION_OPTION_KEY
    }
    return StageSpec(
        stage_type=stage.stage_type,
        theory=stage.theory,
        modifiers=frozenset(modifier for modifier in stage.modifiers if modifier is not Modifier.DISPERSION),
        label=stage.label,
        options=options or None,
    )


def apply_phase_diagram_recipe(
    stages: Iterable[StageSpec],
    applied: Iterable[Any],
    consideration_ids: Iterable[str],
) -> tuple[tuple[StageSpec, ...], list[Any], dict[str, Any]]:
    """Remove dispersion and check spin after the shared resolution.

    ``applied`` are the shared resolution's ``AppliedDefaultTreatment``
    objects. Returns the stages, the applied treatments and the recipe record.
    """

    stages = tuple(stages)
    applied = list(applied)
    triggered = sorted(
        {
            str(consideration_id)
            for consideration_id in consideration_ids
            if str(consideration_id).startswith(DISPERSION_CONSIDERATION_PREFIX)
        }
        | {
            str(treatment.consideration_id)
            for treatment in applied
            if treatment.modifier is Modifier.DISPERSION
        }
    )
    stripped_stage_indices = [
        index for index, stage in enumerate(stages, start=1) if stage_has_dispersion(stage)
    ]
    stages = tuple(_without_dispersion(stage) for stage in stages)
    applied = [treatment for treatment in applied if treatment.modifier is not Modifier.DISPERSION]

    require_spin_polarised(stages)
    require_no_dispersion(stages)
    spin_consideration_ids = sorted(
        str(treatment.consideration_id)
        for treatment in applied
        if treatment.modifier is Modifier.SPIN_POLARIZED
    )
    record = recipe_record(
        removed_dispersion_triggers=triggered,
        dispersion_removed_from_stages=stripped_stage_indices,
        spin_consideration_ids=spin_consideration_ids,
    )
    return stages, applied, record


def require_no_dispersion(stages: Iterable[StageSpec]) -> None:
    """Refuse a phase-diagram plan that still carries a dispersion setting."""

    remaining = [index for index, stage in enumerate(stages, start=1) if stage_has_dispersion(stage)]
    if remaining:
        raise CalculationValidationError(
            "A phase-diagram static must not use a dispersion correction; the plan is refused.",
            suggestion="This is a BMD Compute fault; report it rather than retrying.",
            diagnostic={"code": DISPERSION_REFUSED_CODE, "stage_indices": remaining},
        )


def require_spin_polarised(stages: Iterable[StageSpec]) -> None:
    """Refuse a phase-diagram plan with a stage that is not Spin Polarised."""

    missing = [
        index for index, stage in enumerate(stages, start=1)
        if Modifier.SPIN_POLARIZED not in stage.modifiers
    ]
    if missing:
        raise CalculationValidationError(
            "A phase-diagram static must be spin-polarised; the plan is refused.",
            suggestion="This is a BMD Compute fault; report it rather than retrying.",
            diagnostic={"code": SPIN_REFUSED_CODE, "stage_indices": missing},
        )


def recipe_record(
    *,
    removed_dispersion_triggers: Iterable[str] = (),
    dispersion_removed_from_stages: Iterable[int] = (),
    spin_consideration_ids: Iterable[str] = (),
) -> dict[str, Any]:
    return {
        "recipe": RECIPE,
        "policy_id": POLICY_ID,
        "policy_version": POLICY_VERSION,
        "level_of_theory": LEVEL_OF_THEORY,
        "spin": {
            "modifier": Modifier.SPIN_POLARIZED.value,
            "applied_by": "BMD-wide always-on spin rule (checked by the recipe)",
            "consideration_ids": list(spin_consideration_ids),
            "initial_magnetic_moments": (
                "pymatgen/Materials Project default moments on every stage, SOC "
                "stages included (docs/methodology.md section 6)"
            ),
            "refusal": "the plan is refused if a stage is not Spin Polarised",
        },
        "dispersion": {
            "applied": False,
            "removed_triggers": list(removed_dispersion_triggers),
            "removed_from_stages": [int(index) for index in dispersion_removed_from_stages],
            "refusal": "the plan is refused if a dispersion setting remains",
        },
        "lab_decision": dict(LAB_DECISION),
    }


def recipe_record_from_flow_spec(flow_spec: Mapping[str, Any] | None) -> dict[str, Any] | None:
    treatments = (flow_spec or {}).get("automatic_treatments") or {}
    record = treatments.get("recipe_policy")
    return dict(record) if isinstance(record, Mapping) else None


__all__ = [
    "DISPERSION_CONSIDERATION_PREFIX",
    "DISPERSION_NOT_APPLICABLE_REASON",
    "DISPERSION_REFUSED_CODE",
    "LAB_DECISION",
    "LEVEL_OF_THEORY",
    "POLICY",
    "POLICY_ID",
    "POLICY_VERSION",
    "RECIPE",
    "SPIN_REFUSED_CODE",
    "apply_phase_diagram_recipe",
    "is_phase_diagram_recipe",
    "recipe_record",
    "recipe_record_from_flow_spec",
    "require_no_dispersion",
    "require_spin_polarised",
    "stage_has_dispersion",
]
