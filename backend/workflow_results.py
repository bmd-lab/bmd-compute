from __future__ import annotations

from dataclasses import dataclass

from backend.calculations.models import CalculationSpec, Purpose, StageType, WorkflowSpec
from backend.calculations.registry import workflow_spec_from_calculation_spec

# The DOS and band-structure payloads are built by the self-contained parser
# that is also sent to POWER, so the web application and the remote parse share
# one implementation of the scientific result payloads.
from backend.remote_result_parser import (  # noqa: F401 - re-exported for callers and tests
    BAND_STRUCTURE_INITIAL_YAXIS_RANGE,
    _band_structure_result_payload,
    _dos_result_payload,
)


@dataclass(frozen=True)
class WorkflowResultPayload:
    summaries: dict[str, dict]
    visualizations: list[dict]


class WorkflowResultRenderer:
    purpose: Purpose
    required_file_keys: tuple[str, ...] = ()
    parse_dos: bool = False
    parse_eigenvalues: bool = False

    def render(
        self,
        *,
        vasprun,
        files: dict,
        local_paths: dict | None = None,
    ) -> WorkflowResultPayload:
        raise NotImplementedError


class DensityOfStatesResultRenderer(WorkflowResultRenderer):
    purpose = Purpose.DOS
    required_file_keys = ("doscar",)
    parse_dos = True

    def render(
        self,
        *,
        vasprun,
        files: dict,
        local_paths: dict | None = None,
    ) -> WorkflowResultPayload:
        del local_paths
        summary, visualization = _dos_result_payload(vasprun, files)
        visualizations = [visualization] if visualization is not None else []
        return WorkflowResultPayload(
            summaries={"dos": summary},
            visualizations=visualizations,
        )


class BandStructureResultRenderer(WorkflowResultRenderer):
    purpose = Purpose.BAND_STRUCTURE
    required_file_keys = ("kpoints",)
    parse_eigenvalues = True

    def render(
        self,
        *,
        vasprun,
        files: dict,
        local_paths: dict | None = None,
    ) -> WorkflowResultPayload:
        summary, visualization = _band_structure_result_payload(
            vasprun,
            files,
            local_paths or {},
        )
        visualizations = [visualization] if visualization is not None else []
        return WorkflowResultPayload(
            summaries={"band_structure": summary},
            visualizations=visualizations,
        )


_WORKFLOW_RESULT_RENDERERS: dict[Purpose, WorkflowResultRenderer] = {
    Purpose.DOS: DensityOfStatesResultRenderer(),
    Purpose.BAND_STRUCTURE: BandStructureResultRenderer(),
}


def workflow_result_renderers(
    spec: CalculationSpec | WorkflowSpec | None,
    *,
    available_file_keys: set[str] | None = None,
) -> tuple[WorkflowResultRenderer, ...]:
    stage_types = _workflow_stage_types(spec)
    if stage_types:
        renderers = []
        if StageType.DOS in stage_types:
            renderers.append(_WORKFLOW_RESULT_RENDERERS[Purpose.DOS])
        if StageType.BAND_STRUCTURE in stage_types:
            renderers.append(_WORKFLOW_RESULT_RENDERERS[Purpose.BAND_STRUCTURE])
        return tuple(renderers)

    if available_file_keys and "doscar" in available_file_keys:
        return (_WORKFLOW_RESULT_RENDERERS[Purpose.DOS],)

    if available_file_keys and "kpoints" in available_file_keys:
        return (_WORKFLOW_RESULT_RENDERERS[Purpose.BAND_STRUCTURE],)

    return ()


def workflow_result_file_keys(
    spec: CalculationSpec | WorkflowSpec | None,
) -> tuple[str, ...]:
    keys: list[str] = []
    for renderer in workflow_result_renderers(spec):
        for key in renderer.required_file_keys:
            if key not in keys:
                keys.append(key)

    return tuple(keys)


# Phonopy outputs of the phonon analysis job, read from the phonon stage's
# nested analysis directory. They are optional result files: a missing or
# incomplete file is reported in the phonon summary and never turns the
# relaxation results of the same workflow into a failure.
PHONON_RESULT_FILES = {
    "phonon_band_structure": "phonon_band_structure.yaml",
    "phonon_dos": "phonon_dos.yaml",
    "phonopy_yaml": "phonopy.yaml",
}


def workflow_has_phonon_results(spec: CalculationSpec | WorkflowSpec | None) -> bool:
    stage_types = _workflow_stage_types(spec)
    return bool(stage_types) and stage_types[-1] is StageType.PHONON_FORCES


def workflow_result_parse_dos(
    spec: CalculationSpec | WorkflowSpec | None,
    *,
    available_file_keys: set[str] | None = None,
) -> bool:
    return any(
        renderer.parse_dos
        for renderer in workflow_result_renderers(
            spec,
            available_file_keys=available_file_keys,
        )
    )


def workflow_result_parse_eigenvalues(
    spec: CalculationSpec | WorkflowSpec | None,
    *,
    available_file_keys: set[str] | None = None,
) -> bool:
    return any(
        renderer.parse_eigenvalues
        for renderer in workflow_result_renderers(
            spec,
            available_file_keys=available_file_keys,
        )
    )


def render_workflow_results(
    spec: CalculationSpec | WorkflowSpec | None,
    *,
    vasprun,
    files: dict,
    local_paths: dict | None = None,
) -> WorkflowResultPayload:
    summaries: dict[str, dict] = {}
    visualizations: list[dict] = []
    renderers = workflow_result_renderers(
        spec,
        available_file_keys=set(files),
    )

    for renderer in renderers:
        payload = renderer.render(
            vasprun=vasprun,
            files=files,
            local_paths=local_paths,
        )
        summaries.update(payload.summaries)
        visualizations.extend(payload.visualizations)

    return WorkflowResultPayload(
        summaries=summaries,
        visualizations=visualizations,
    )


def _workflow_stage_types(
    spec: CalculationSpec | WorkflowSpec | None,
) -> tuple[StageType, ...]:
    if isinstance(spec, WorkflowSpec):
        return tuple(stage.stage_type for stage in spec.stages)

    if isinstance(spec, CalculationSpec):
        try:
            workflow_spec = workflow_spec_from_calculation_spec(spec)
        except Exception:
            return ()
        return tuple(stage.stage_type for stage in workflow_spec.stages)

    return ()


__all__ = [
    "BandStructureResultRenderer",
    "DensityOfStatesResultRenderer",
    "WorkflowResultPayload",
    "WorkflowResultRenderer",
    "render_workflow_results",
    "PHONON_RESULT_FILES",
    "workflow_has_phonon_results",
    "workflow_result_file_keys",
    "workflow_result_parse_dos",
    "workflow_result_parse_eigenvalues",
    "workflow_result_renderers",
]
