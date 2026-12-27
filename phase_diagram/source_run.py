"""The BMD run that unlocks a phase diagram (read-only).

The Phase Diagram option for a compound is locked until that compound has a
completed BMD run whose workflow includes the BMD Standard Geometry Relaxation
(for example Electronic density of states). The run's final relaxed
structure (the CONTCAR of its last relaxation, or of the geometry the adaptive
convergence accepted) is used as-is, whether or not DFT-D3 was on in that
relaxation. Nothing is written on POWER.

From BMD standard 3, Relaxed Energy and Relaxed structure are the r2SCAN
standard and carry no PBE relaxation, so they do not unlock a phase diagram
while the phase-diagram static is still PBE: a PBE single point on an r2SCAN
geometry would mix the two standards. Spec PR 5 (``phase_diagram_static/2``)
moves the static to r2SCAN and the unlock rule with it.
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
    "includes the BMD Standard Geometry Relaxation (for example Electronic density of states). "
    "Run one first, then start from its job ID."
)


def relaxation_location(submission_spec: dict) -> tuple[str, bool, str]:
    """``(relaxed_structure_dir, d3_in_relaxation, recipe)`` of a recorded run.

    Raises ``LockedError`` when the run did not use the BMD Standard Geometry
    Relaxation.
    """

    from backend.calculations.models import Modifier, StageType
    from backend.calculations.registry import workflow_stage_directories
    from backend.results import geometry_convergence_directory, workflow_spec_from_submission_spec

    workflow = workflow_spec_from_submission_spec(submission_spec)
    run_dir = str(((submission_spec or {}).get("paths") or {}).get("run_dir") or "")
    if workflow is None or not run_dir:
        raise LockedError("This job's BMD record does not describe its workflow.", UNLOCK_SUGGESTION)
    stages = list(workflow.stages)
    relax_indices = [index for index, stage in enumerate(stages) if stage.stage_type is StageType.RELAX]
    # The BMD Standard Geometry Relaxation records its frozen plane-wave cutoff
    # on its relaxation stages (backend.calculations.geometry_relaxation).
    if not relax_indices or "plane_wave_cutoff" not in dict(stages[relax_indices[-1]].options or {}):
        raise LockedError(
            "This job did not use the BMD Standard Geometry Relaxation, so it cannot unlock a phase diagram.",
            UNLOCK_SUGGESTION,
        )
    d3 = any(Modifier.DISPERSION in stages[index].modifiers for index in relax_indices)
    convergence_dir = geometry_convergence_directory(run_dir, workflow)
    if convergence_dir is not None:
        from backend.calculations.geometry_convergence import ACCEPTED_DIRECTORY

        directory = posixpath.join(convergence_dir, ACCEPTED_DIRECTORY)
    else:
        directories = workflow_stage_directories(workflow)
        directory = posixpath.join(run_dir.rstrip("/"), directories[relax_indices[-1]]) if directories else run_dir
    return directory, d3, str(workflow.recipe or "custom")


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


__all__ = ["LockedError", "MAX_ELEMENTS", "SourceRun", "load_source_run", "relaxation_location"]
