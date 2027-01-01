"""The BMD run that unlocks a phase diagram (read-only).

The Phase Diagram option for a compound is locked until that compound has an
ended BMD run whose workflow includes the r2SCAN standard's relaxation
(``MP24RelaxMaker``; for example Relaxed Energy or Relaxed structure). The BMD
target's geometry is that r2SCAN-relaxed structure, the CONTCAR of the run's
last r2SCAN relaxation, used as-is (r2SCAN spec section 5). Nothing is written
on POWER.

A run whose last relaxation is PBE (BMD's two-pass PBE relaxation: phonons,
Custom PBE chains, and every run before v2.0.0)
does not unlock a phase diagram: an r2SCAN single point on a PBE geometry would
mix two standards (v1.11.0 unlocked on the two-pass PBE relaxation, for the
PBE recipe policy 1).

The run may have ended in any SLURM state; its r2SCAN relaxation must be one
VASP converged (Lee Burton, 28 Dec 2026: a TIMEOUT job's converged r2SCAN
relaxation is on the hull, marked TIMEOUT; an unconverged one gives the
statement and no values). Up to v1.11.0 (feb3628) only a COMPLETED job with
exit code 0:0 unlocked.
"""

from __future__ import annotations

import posixpath
from dataclasses import dataclass
from typing import Any, Callable

MAX_ELEMENTS = 4
# CONTCAR is read whole: a VASP output is never capped (R18, 28 Dec 2026; up to v1.11.0,
# feb3628, refused above 4 MiB).
# The longest wait for the relaxation's verdict from POWER.
OUTCOME_SILENCE_S = 300


class LockedError(ValueError):
    """Phase diagram is locked for this job (the message says why)."""

    def __init__(self, message: str, suggestion: str = ""):
        super().__init__(message)
        self.message = message
        self.suggestion = suggestion


@dataclass
class SourceRun:
    job_id: str
    recipe: str
    d3_in_relaxation: bool
    structure: Any
    contcar_path: str
    run_dir: str
    job_state: str = ""
    relaxation_outcome: dict | None = None

    @property
    def elements(self) -> tuple[str, ...]:
        return tuple(sorted(el.symbol for el in self.structure.composition.elements))

    @property
    def formula(self) -> str:
        return self.structure.composition.reduced_formula


UNLOCK_SUGGESTION = (
    "Phase diagram unlocks once the compound has a BMD calculation that "
    "includes the BMD standard r2SCAN relaxation (for example Relaxed Energy or Relaxed structure). "
    "Run one first, then start from its job ID."
)


def relaxation_location(submission_spec: dict) -> tuple[str, bool, str]:
    """``(relaxed_structure_dir, d3_in_relaxation, recipe)`` of a recorded run.

    Raises ``LockedError`` when the run's last relaxation is not the r2SCAN
    standard's relaxation.
    """

    from backend.calculations import r2scan_standard
    from backend.calculations.models import Modifier, StageType
    from backend.calculations.registry import workflow_stage_directories
    from backend.results import workflow_spec_from_submission_spec

    workflow = workflow_spec_from_submission_spec(submission_spec)
    run_dir = str(((submission_spec or {}).get("paths") or {}).get("run_dir") or "")
    if workflow is None or not run_dir:
        raise LockedError("This job's BMD record does not describe its workflow.", UNLOCK_SUGGESTION)
    stages = list(workflow.stages)
    from backend.calculations import validation_plans

    # A validation plan scales the k-point rule, so its static is not the r2SCAN standard's recipe and
    # compatibility.py would keep it off the hull (RC-004); say so when the diagram is unlocked.
    # bmd-criterion: RC-004
    if validation_plans.workflow_record(workflow) is not None:
        raise LockedError(
            "This job is a validation run (KSPACING scaled), not the BMD standard, so it cannot unlock a "
            "phase diagram.",
            UNLOCK_SUGGESTION,
        )
    relax_indices = [index for index, stage in enumerate(stages) if stage.stage_type is StageType.RELAX]
    # The last relaxation must be the r2SCAN standard's (MP24RelaxMaker), marked
    # or not (an unmarked Custom r2SCAN relaxation builds the same job).
    if not relax_indices or r2scan_standard.implicit_job(stages[relax_indices[-1]]) != r2scan_standard.RELAX:
        raise LockedError(
            "This job's final relaxation is not the BMD standard r2SCAN relaxation, so it cannot unlock a "
            "phase diagram.",
            UNLOCK_SUGGESTION,
        )
    d3 = any(Modifier.DISPERSION in stages[index].modifiers for index in relax_indices)
    directories = workflow_stage_directories(workflow)
    directory = posixpath.join(run_dir.rstrip("/"), directories[relax_indices[-1]]) if directories else run_dir
    return directory, d3, str(workflow.recipe or "custom")


def unlocks_phase_diagram(submission_spec) -> bool:
    """Whether this recorded run's relaxation can unlock a phase diagram (no remote read)."""

    if not isinstance(submission_spec, dict):
        return False
    try:
        relaxation_location(submission_spec)
    except LockedError:
        return False
    return True


def load_source_run(
    job_id: str,
    *,
    monitor: Callable[[str], dict] | None = None,
    read_text: Callable[[str], str] | None = None,
    read_outcome: Callable[[str], dict] | None = None,
) -> SourceRun:
    from backend.monitoring import RESUMED_SUBMISSION_SPEC_KEY, is_valid_slurm_job_id, monitor_job, strip_job_id
    from backend.results import job_has_ended

    stripped = strip_job_id(job_id)
    if not is_valid_slurm_job_id(stripped):
        raise LockedError("Enter the numeric SLURM job ID of a finished BMD calculation.")
    result = (monitor or monitor_job)(stripped)
    spec = result.get(RESUMED_SUBMISSION_SPEC_KEY) if isinstance(result, dict) else None
    if not isinstance(spec, dict):
        raise LockedError(f"BMD Compute has no record of job {stripped}.", UNLOCK_SUGGESTION)
    if not job_has_ended(result):
        state = str(result.get("slurm_state") or result.get("summary") or "unknown")
        raise LockedError(
            f"Job {stripped} has not ended (state: {state}), so Phase diagram is locked.",
            UNLOCK_SUGGESTION,
        )
    directory, d3, recipe = relaxation_location(spec)
    outcome = (read_outcome or _read_remote_outcome)(directory)
    status = (outcome or {}).get("status")
    if status == "not_converged":
        raise LockedError(f"Job {stripped}'s r2SCAN relaxation: {outcome.get('statement')}.", UNLOCK_SUGGESTION)
    if status == "not_finished":
        raise LockedError(
            f"Job {stripped}'s r2SCAN relaxation did not finish ({outcome.get('reason')}), so Phase diagram is locked.",
            UNLOCK_SUGGESTION,
        )
    if status != "converged":
        # Only a relaxation VASP converged goes on the hull (Q3, 28 Dec 2026).
        reason = ((outcome or {}).get("convergence_assessment") or {}).get("reason") or "no verdict was read"
        raise LockedError(
            f"Job {stripped}'s r2SCAN relaxation: Convergence not assessed (BMD defect): {reason}.",
            UNLOCK_SUGGESTION,
        )
    contcar_path = posixpath.join(directory, "CONTCAR")
    text = (read_text or _read_remote_text)(contcar_path)
    try:
        from pymatgen.io.vasp import Poscar

        structure = Poscar.from_str(text).structure
    except Exception:  # noqa: BLE001
        raise LockedError(f"The relaxed structure of job {stripped} could not be read.") from None
    source = SourceRun(
        job_id=stripped,
        recipe=recipe,
        d3_in_relaxation=d3,
        structure=structure,
        contcar_path=contcar_path,
        run_dir=str((spec.get("paths") or {}).get("run_dir") or ""),
        job_state=str(result.get("slurm_state") or ""),
        relaxation_outcome={"status": status},
    )
    if len(source.elements) > MAX_ELEMENTS:
        raise LockedError(
            f"Phase diagrams are limited to {MAX_ELEMENTS} elements; {source.formula} has {len(source.elements)}."
        )
    return source


def _read_remote_outcome(directory: str) -> dict:
    """VASP's verdict on the relaxation in ``directory``, read on POWER (read-only)."""

    from pathlib import Path

    from backend.config import DEFAULT_REMOTE_PYTHON
    from backend.remote_result_parser import RESULT_SECTION_REPORTED
    from backend.remote_runtime import connected_remote_runner, default_connection_profile
    from backend.results import remote_result_sections

    import backend.remote_result_parser as parser_module

    entry = {"stage": 1, "stage_type": "relax", "directory": directory}
    source = (
        Path(parser_module.__file__).read_text(encoding="utf-8")
        + "\n\nif __name__ == '__main__':\n"
        + f"    emit_result_section({RESULT_SECTION_REPORTED!r}, stage_outcome({entry!r}))\n"
    )
    try:
        with connected_remote_runner(profile=default_connection_profile()) as runner:
            command = runner.run_python_sections(source, python=DEFAULT_REMOTE_PYTHON, silence_timeout_s=OUTCOME_SILENCE_S)
        outcome = dict(remote_result_sections(command.stdout or "")).get(RESULT_SECTION_REPORTED)
    except Exception:  # noqa: BLE001 - classified, never echoed
        outcome = None
    if outcome is None:
        raise LockedError("BMD Compute could not read the relaxation's convergence on POWER; retry later.")
    return outcome


def _read_remote_text(path: str) -> str:
    from backend.remote_runtime import connected_remote_runner, default_connection_profile

    try:
        with connected_remote_runner(profile=default_connection_profile()) as runner:
            if not runner.is_file(path):
                raise LockedError("The relaxed structure (CONTCAR) of this job is missing on POWER.")
            return runner.read_text(path)
    except LockedError:
        raise
    except Exception:  # noqa: BLE001 - classified, never echoed
        raise LockedError("BMD Compute could not reach POWER to read the relaxed structure; retry later.") from None


__all__ = [
    "LockedError",
    "MAX_ELEMENTS",
    "SourceRun",
    "load_source_run",
    "relaxation_location",
    "unlocks_phase_diagram",
]
