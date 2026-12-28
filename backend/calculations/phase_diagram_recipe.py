"""The phase-diagram static: one spin-polarised r2SCAN static with no dispersion.

Recipe policy 2 (BMD standard 3, r2SCAN spec section 5; Lee Burton accepted the
spec's recommendations on 26 Dec 2026 and the MP24 amendment on 27 Dec 2026):
every hull entry, the BMD target and every Materials Project phase, gets one
r2SCAN static, atomate2's ``MP24StaticMaker`` unmodified (680 eV, ``KSPACING``
0.22 for a static with no previous job, tetrahedron), on an already relaxed
geometry: the BMD target's r2SCAN-relaxed structure and the MP phases' structures
as MP serves them (MP's own r2SCAN structure wherever MP has one). No mixing of
functionals, no correction scheme, raw energies. Policy 1 (v1.11.0) was a PBE
static at BMD's static k-point rule; its statics are never reused on a policy-2
hull.

The recipe is the r2SCAN standard's static job resolved with BMD's ordinary
automatic treatments (always-on spin, SOC rule, admission), checked and changed
here after the shared resolution so that it holds whatever the general rules
become:

* **Always spin-polarised (checked).** BMD's always-on spin rule puts the Spin
  Polarised modifier on every stage, SOC stages included, with the
  pymatgen/Materials Project default starting moments (``docs/methodology.md``
  section 6). The recipe refuses a plan with a stage that is not Spin
  Polarised.
* **Never dispersion-corrected.** Every dispersion treatment is removed from
  every stage, whichever rule triggered it. If a dispersion setting is still
  present after that, the plan is refused.
* **Never +U** (r2SCAN spec section 4.1): method considerations policy 9 raises
  no +U consideration on a plan without a PBE stage, and the phase-diagram
  feature refuses a plan or a run that carries +U.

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
POLICY_VERSION = 2
POLICY = f"{POLICY_ID}/{POLICY_VERSION}"

# Every BMD dispersion trigger is a Method Consideration with this prefix.
DISPERSION_CONSIDERATION_PREFIX = "dispersion."
DISPERSION_REFUSED_CODE = "phase_diagram_static_dispersion_present"
SPIN_REFUSED_CODE = "phase_diagram_static_not_spin_polarised"
DISPERSION_NOT_APPLICABLE_REASON = (
    "The phase-diagram static never applies a dispersion correction "
    "(r2SCAN across the whole hull, no dispersion: r2SCAN spec section 4.2)."
)

LEVEL_OF_THEORY = (
    "Spin-polarised r2SCAN single points on BMD r2SCAN-relaxed or MP-relaxed geometries"
)
LAB_DECISION = {
    "topic": "Phase diagram on the r2SCAN standard",
    "date": "2026-12-26",
    "decided_by": "Lee Burton",
    "rule": (
        "Every hull entry gets one r2SCAN static (MP24StaticMaker, amended 27 Dec "
        "2026) on its already relaxed geometry (the BMD target's r2SCAN-relaxed "
        "structure, Materials Project experimental phases as MP serves them, MP's "
        "r2SCAN structure preferred): spin-polarised, no dispersion, no +U, raw "
        "energies, no correction scheme (r2SCAN spec section 5 and question 10)."
    ),
    "justification": (
        "One functional across the hull removes the GGA/GGA+U mixing problem at "
        "its root, so no correction scheme is needed (r2SCAN spec section 1)."
    ),
    "supersedes": (
        "Phase diagram, first release (Lee Burton, 18 Dec 2026): one PBE static "
        "at BMD settings per entry; recipe policy 1, reproduced by v1.11.0"
    ),
}


def is_phase_diagram_recipe(recipe: str | None) -> bool:
    return recipe == RECIPE


def stage_has_dispersion(stage: StageSpec) -> bool:
    return Modifier.DISPERSION in stage.modifiers or DISPERSION_OPTION_KEY in dict(stage.options or {})


def apply_phase_diagram_recipe(
    stages: Iterable[StageSpec],
    applied: Iterable[Any],
    consideration_ids: Iterable[str],
) -> tuple[tuple[StageSpec, ...], list[Any], dict[str, Any]]:
    """Record the dispersion triggers and check spin and dispersion after the shared resolution.

    ``applied`` are the shared resolution's ``AppliedDefaultTreatment``
    objects. Returns the stages, the applied treatments and the recipe record.
    Policy 2: the stage is the r2SCAN standard's static, and BMD gives DFT-D3
    to PBE stages only, so there is nothing to strip; a trigger that fired is
    recorded, and a dispersion setting that is present is refused (policy 1
    stripped D3 from the PBE static and recorded the stripped stages).
    """

    stages = tuple(stages)
    applied = list(applied)
    triggered = sorted(
        {
            str(consideration_id)
            for consideration_id in consideration_ids
            if str(consideration_id).startswith(DISPERSION_CONSIDERATION_PREFIX)
        }
    )
    require_spin_polarised(stages)
    require_no_dispersion(stages)
    spin_consideration_ids = sorted(
        str(treatment.consideration_id)
        for treatment in applied
        if treatment.modifier is Modifier.SPIN_POLARIZED
    )
    record = recipe_record(
        removed_dispersion_triggers=triggered,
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
            # Policy 1 also wrote "removed_from_stages" (the PBE stages D3 was
            # stripped from); old records keep it and readers ignore it.
            "removed_triggers": list(removed_dispersion_triggers),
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
