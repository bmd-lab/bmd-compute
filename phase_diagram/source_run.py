"""The BMD run that unlocks a phase diagram (read-only).

The Phase Diagram option for a compound is locked until that compound has a
completed BMD run whose workflow includes the r2SCAN standard's relaxation
(``MP24RelaxMaker``; for example Relaxed Energy or Relaxed structure). The BMD
target's geometry is that r2SCAN-relaxed structure, the CONTCAR of the run's
last r2SCAN relaxation, used as-is (r2SCAN spec section 5). Nothing is written
on POWER.

A run whose last relaxation is PBE (BMD's two-pass PBE relaxation: the HSE06
DOS and band structure until spec PR 7, phonons, and every run before v2.0.0)
does not unlock a phase diagram: an r2SCAN single point on a PBE geometry would
mix two standards (v1.11.0 unlocked on the two-pass PBE relaxation, for the
PBE recipe policy 1).
"""

from __future__ import annotations

import posixpath
from dataclasses import dataclass
from typing import Any, Callable

MAX_ELEMENTS = 4
CONTCAR_MAX_BYTES = 4 * 1024 * 1024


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

    @property
    def elements(self) -> tuple[str, ...]:
        return tuple(sorted(el.symbol for el in self.structure.composition.elements))

    @property
    def formula(self) -> str:
        return self.structure.composition.reduced_formula


UNLOCK_SUGGESTION = (
    "Phase diagram unlocks once the compound has a completed BMD calculation that "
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
) -> SourceRun:
    from backend.monitoring import RESUMED_SUBMISSION_SPEC_KEY, is_valid_slurm_job_id, monitor_job, strip_job_id
    from backend.results import monitoring_indicates_success

    stripped = strip_job_id(job_id)
    if not is_valid_slurm_job_id(stripped):
        raise LockedError("Enter the numeric SLURM job ID of a finished BMD calculation.")
    result = (monitor or monitor_job)(stripped)
    spec = result.get(RESUMED_SUBMISSION_SPEC_KEY) if isinstance(result, dict) else None
    if not isinstance(spec, dict):
        raise LockedError(f"BMD Compute has no record of job {stripped}.", UNLOCK_SUGGESTION)
    if not monitoring_indicates_success(result):
        state = str(result.get("summary") or result.get("slurm_state") or "unknown")
        raise LockedError(
            f"Job {stripped} has not completed successfully (state: {state}), so Phase diagram is locked.",
            UNLOCK_SUGGESTION,
        )
    directory, d3, recipe = relaxation_location(spec)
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
    )
    if len(source.elements) > MAX_ELEMENTS:
        raise LockedError(
            f"Phase diagrams are limited to {MAX_ELEMENTS} elements; {source.formula} has {len(source.elements)}."
        )
    return source


def _read_remote_text(path: str) -> str:
    from backend.remote_runtime import connected_remote_runner, default_connection_profile

    try:
        with connected_remote_runner(profile=default_connection_profile()) as runner:
            if not runner.is_file(path):
                raise LockedError("The relaxed structure (CONTCAR) of this job is missing on POWER.")
            return runner.read_text(path, max_bytes=CONTCAR_MAX_BYTES)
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
