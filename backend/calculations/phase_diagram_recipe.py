"""The phase-diagram static: one spin-polarised PBE static with no dispersion.

Lee Burton's first-release phase diagram (Dec 2026) computes every hull entry
with one PBE Static Energy on an already relaxed geometry: the BMD-relaxed
compound (whose relaxation may have used DFT-D3) and Materials Project
experimental phases at their MP-relaxed geometries. Level of theory:
spin-polarised PBE single points on BMD-relaxed (possibly PBE-D3) or
MP-relaxed geometries.

The recipe is the ``energy_only`` stage shape resolved with BMD's ordinary
automatic treatments (+U policy, SOC rule, cutoffs, admission, the static
k-point rule) with two differences, both applied here after the shared
resolution so that they hold whatever the general rules become:

* **Always spin-polarised.** The existing Spin Polarised modifier is put on
  every stage, whatever the element-based spin screen says. Starting moments
  follow the existing BMD rule for Spin Polarised stages (pymatgen/Materials
  Project defaults; ``docs/methodology.md`` section 6). This does not rely on
  any BMD-wide always-on spin change.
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

# The consideration under which the recipe itself applies Spin Polarised.
ALWAYS_SPIN_CONSIDERATION_ID = "phase_diagram.always_spin_polarised"
# Every BMD dispersion trigger is a Method Consideration with this prefix.
DISPERSION_CONSIDERATION_PREFIX = "dispersion."
DISPERSION_REFUSED_CODE = "phase_diagram_static_dispersion_present"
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


def _with_spin(stage: StageSpec) -> StageSpec:
    return StageSpec(
        stage_type=stage.stage_type,
        theory=stage.theory,
        modifiers=frozenset({*stage.modifiers, Modifier.SPIN_POLARIZED}),
        label=stage.label,
        options=stage.options,
    )


def apply_phase_diagram_recipe(
    stages: Iterable[StageSpec],
    applied: Iterable[Any],
    consideration_ids: Iterable[str],
    *,
    make_treatment,
) -> tuple[tuple[StageSpec, ...], list[Any], dict[str, Any]]:
    """Apply the recipe's two differences after the shared resolution.

    ``applied`` are the shared resolution's ``AppliedDefaultTreatment``
    objects; ``make_treatment(consideration_id, modifier, stages)`` builds one
    (kept in ``default_treatments`` to avoid an import cycle). Returns the
    stages, the applied treatments and the recipe record.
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

    spin_by_screen = any(treatment.modifier is Modifier.SPIN_POLARIZED for treatment in applied)
    stages = tuple(_with_spin(stage) for stage in stages)
    if not spin_by_screen:
        applied.append(make_treatment(ALWAYS_SPIN_CONSIDERATION_ID, Modifier.SPIN_POLARIZED, stages))

    require_no_dispersion(stages)
    record = recipe_record(
        removed_dispersion_triggers=triggered,
        dispersion_removed_from_stages=stripped_stage_indices,
        spin_also_triggered_by_screen=spin_by_screen,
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


def recipe_record(
    *,
    removed_dispersion_triggers: Iterable[str] = (),
    dispersion_removed_from_stages: Iterable[int] = (),
    spin_also_triggered_by_screen: bool = False,
) -> dict[str, Any]:
    return {
        "recipe": RECIPE,
        "policy_id": POLICY_ID,
        "policy_version": POLICY_VERSION,
        "level_of_theory": LEVEL_OF_THEORY,
        "spin": {
            "modifier": Modifier.SPIN_POLARIZED.value,
            "applied_by": "recipe",
            "consideration_id": ALWAYS_SPIN_CONSIDERATION_ID,
            "also_triggered_by_spin_screen": bool(spin_also_triggered_by_screen),
            "initial_magnetic_moments": (
                "BMD rule for Spin Polarised stages: pymatgen/Materials Project "
                "default moments (docs/methodology.md section 6)"
            ),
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
    "ALWAYS_SPIN_CONSIDERATION_ID",
    "DISPERSION_CONSIDERATION_PREFIX",
    "DISPERSION_NOT_APPLICABLE_REASON",
    "DISPERSION_REFUSED_CODE",
    "LAB_DECISION",
    "LEVEL_OF_THEORY",
    "POLICY",
    "POLICY_ID",
    "POLICY_VERSION",
    "RECIPE",
    "apply_phase_diagram_recipe",
    "is_phase_diagram_recipe",
    "recipe_record",
    "recipe_record_from_flow_spec",
    "require_no_dispersion",
    "stage_has_dispersion",
]
