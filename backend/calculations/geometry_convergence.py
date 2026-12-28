"""Reader of v1.11.0-and-earlier geometry-convergence records only.

BMD Adaptive Geometry Relaxation v1 (``bmd_compute.geometry_convergence/1``)
ran in v1.11.0 (feb3628) and earlier: after the final pass of the BMD
two-pass relaxation it probed the geometry at a higher plane-wave cutoff,
ran at most one refinement relaxation, and stopped the workflow when the
probe did not meet BMD's force, pressure, stress and magnetisation
thresholds. v2.0.0 removed it (Lee Burton, 28 Dec 2026: "vasp is the
software that decides to abort or not"). New plans carry no record and run
no controller; VASP's own convergence decides.

Runs made with v1.11.0 and earlier keep their stored record
(``geometry_convergence/geometry_convergence.json`` under the run directory)
and their accepted geometry (``geometry_convergence/accepted/``). The names
below let the results, monitoring and Methods readers find those files and
the record each old stage carried in its stored workflow. Nothing here plans,
validates or runs anything.
"""

from __future__ import annotations

from typing import Any, Mapping

OPTION_KEY = "geometry_convergence"
STAGE_DIRECTORY = "geometry_convergence"
RECORD_FILENAME = "geometry_convergence.json"
ACCEPTED_DIRECTORY = "accepted"


def stage_convergence_record(stage) -> dict[str, Any] | None:
    """The record a stage of a stored (v1.11.0-and-earlier) workflow carries, if any."""

    value = dict(getattr(stage, "options", None) or {}).get(OPTION_KEY)
    return dict(value) if isinstance(value, Mapping) else None


__all__ = ["ACCEPTED_DIRECTORY", "OPTION_KEY", "RECORD_FILENAME", "STAGE_DIRECTORY", "stage_convergence_record"]
