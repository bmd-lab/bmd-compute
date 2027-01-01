"""Strict validation of machine-API plan requests.

Validation is explicit and closed: every object accepts only the listed keys,
and errors name the offending field and a fixed problem code without echoing
the submitted value. This module checks request *shape* only. Whether a
Desired Output, stage, theory, modifier, option or resource value is
scientifically or operationally admissible is decided by BMD Compute's
existing methodology and resource code, never here.

Request (``schema_version`` 1)::

    {
      "structure": {"format": "poscar" | "cif", "text": "<structure file text>",
                    "starting_magnetic_moments": [number, ...]},   # optional, one per site
      "workflow": {"desired_output": "<Desired Output id>"}
               | {"custom": {"stages": [{"stage_type": ..., "theory": ...,
                                         "modifiers": [...], "options": {...}}]}},
      "resources": {"cpus": int, "memory_gb": int, "walltime": "H:MM:SS",
                    "queue": str},           # optional; every key optional;
                                             # an omitted key means Automatic
      "validation": {"kspacing_factor": number}   # optional; r2SCAN spec PR 8:
                                             # a validation-only Relaxed Energy plan,
                                             # "not the BMD standard"
    }
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any


MAX_REQUEST_BYTES = 3 * 1024 * 1024
MAX_STRUCTURE_CHARS = 2 * 1024 * 1024
MAX_CUSTOM_STAGES = 16
MAX_MODIFIERS = 8
MAX_IDENTIFIER_CHARS = 64
STRUCTURE_FORMATS = ("poscar", "cif")
# The New structure (USPEX) choice; see parse_structure_search_plan_request.
STRUCTURE_SEARCH_OUTPUT = "new_structure"

_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9_]{0,63}$")
_WALLTIME = re.compile(r"^[0-9]{1,4}:[0-5][0-9]:[0-5][0-9]$")
_QUEUE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

TOP_LEVEL_KEYS = frozenset({"structure", "workflow", "resources", "validation"})
VALIDATION_KEYS = frozenset({"kspacing_factor"})
STRUCTURE_KEYS = frozenset({"format", "text", "starting_magnetic_moments"})
MAX_STARTING_MOMENTS = 100_000
WORKFLOW_KEYS = frozenset({"desired_output", "custom"})
CUSTOM_KEYS = frozenset({"stages"})
STAGE_KEYS = frozenset({"stage_type", "theory", "modifiers", "options"})
RESOURCE_KEYS = frozenset({"cpus", "memory_gb", "walltime", "queue"})


class PlanRequestError(Exception):
    def __init__(self, errors: list[dict[str, str]]):
        super().__init__("invalid plan request")
        self.errors = errors


@dataclass(frozen=True)
class PlanRequest:
    structure_format: str
    structure_text: str
    desired_output: str | None
    custom_workflow: dict[str, Any] | None
    resources: dict[str, Any]
    # r2SCAN spec PR 8: per-site starting moments (None: BMD's defaults).
    starting_magnetic_moments: tuple[float, ...] | None = None
    # r2SCAN spec PR 8: a validation plan's KSPACING factor (None: the BMD standard).
    validation_kspacing_factor: float | None = None

    @property
    def workflow_mode(self) -> str:
        return "desired_output" if self.desired_output is not None else "custom"


def _error(errors: list, field: str, problem: str) -> None:
    errors.append({"field": field, "problem": problem})


def _closed_object(errors: list, value: Any, field: str, allowed: frozenset[str]) -> dict | None:
    if not isinstance(value, dict):
        _error(errors, field, "must_be_object")
        return None
    for key in sorted(set(value) - allowed, key=str):
        _error(errors, f"{field}.{key}" if field else str(key), "unknown_field")
    return value


def _strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_plan_request(document: Any) -> PlanRequest:
    errors: list[dict[str, str]] = []
    top = _closed_object(errors, document, "", TOP_LEVEL_KEYS)
    if top is None:
        raise PlanRequestError(errors)

    structure_format = structure_text = starting_magnetic_moments = None
    structure = _closed_object(errors, top.get("structure"), "structure", STRUCTURE_KEYS) if "structure" in top else None
    if "structure" not in top:
        _error(errors, "structure", "required")
    elif structure is not None:
        fmt = structure.get("format")
        if not isinstance(fmt, str) or fmt.strip().lower() not in STRUCTURE_FORMATS:
            _error(errors, "structure.format", "must_be_poscar_or_cif")
        else:
            structure_format = fmt.strip().lower()
        text = structure.get("text")
        if not isinstance(text, str) or not text.strip():
            _error(errors, "structure.text", "must_be_nonempty_string")
        elif len(text) > MAX_STRUCTURE_CHARS:
            _error(errors, "structure.text", "too_large")
        elif "\x00" in text:
            _error(errors, "structure.text", "invalid_characters")
        else:
            structure_text = text
        if "starting_magnetic_moments" in structure:
            starting_magnetic_moments = _parse_starting_moments(errors, structure["starting_magnetic_moments"])

    desired_output = custom_workflow = None
    if "workflow" not in top:
        _error(errors, "workflow", "required")
    else:
        workflow = _closed_object(errors, top.get("workflow"), "workflow", WORKFLOW_KEYS)
        if workflow is not None:
            present = [key for key in ("desired_output", "custom") if key in workflow]
            if len(present) != 1:
                _error(errors, "workflow", "exactly_one_of_desired_output_or_custom")
            elif present[0] == "desired_output":
                value = workflow["desired_output"]
                if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
                    _error(errors, "workflow.desired_output", "must_be_identifier")
                elif value == STRUCTURE_SEARCH_OUTPUT:
                    # Formula-based structure prediction is not a structure-based
                    # Desired Output; it is planned by /structure-search-plans and
                    # cannot be prepared or submitted.
                    _error(errors, "workflow.desired_output", "use_structure_search_plans")
                else:
                    desired_output = value
            else:
                custom_workflow = _parse_custom_workflow(errors, workflow["custom"])

    resources: dict[str, Any] = {}
    if "resources" in top and top["resources"] is not None:
        resource_object = _closed_object(errors, top["resources"], "resources", RESOURCE_KEYS)
        if resource_object is not None:
            for key in ("cpus", "memory_gb"):
                if key in resource_object:
                    if not _strict_int(resource_object[key]) or resource_object[key] <= 0:
                        _error(errors, f"resources.{key}", "must_be_positive_integer")
                    else:
                        resources[key] = resource_object[key]
            if "walltime" in resource_object:
                value = resource_object["walltime"]
                if not isinstance(value, str) or not _WALLTIME.fullmatch(value):
                    _error(errors, "resources.walltime", "must_be_hh_mm_ss")
                else:
                    resources["walltime"] = value
            if "queue" in resource_object:
                value = resource_object["queue"]
                if not isinstance(value, str) or not _QUEUE.fullmatch(value):
                    _error(errors, "resources.queue", "must_be_identifier")
                else:
                    resources["queue"] = value

    validation_kspacing_factor = None
    if "validation" in top and top["validation"] is not None:
        validation = _closed_object(errors, top["validation"], "validation", VALIDATION_KEYS)
        if validation is not None:
            factor = validation.get("kspacing_factor")
            # Shape only; which factors are offered, and for which Desired Output,
            # is backend.calculations.validation_plans.
            if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor):
                _error(errors, "validation.kspacing_factor", "must_be_number")
            else:
                validation_kspacing_factor = float(factor)

    if errors:
        raise PlanRequestError(errors)
    return PlanRequest(
        structure_format=structure_format,
        structure_text=structure_text,
        desired_output=desired_output,
        custom_workflow=custom_workflow,
        resources=resources,
        starting_magnetic_moments=starting_magnetic_moments,
        validation_kspacing_factor=validation_kspacing_factor,
    )


def _parse_starting_moments(errors: list, value: Any) -> tuple[float, ...] | None:
    """Shape only: a non-empty list of finite numbers. The count is checked against
    the structure's sites when it is read (``backend.parser.with_starting_moments``)."""

    field = "structure.starting_magnetic_moments"
    # bmd-criterion: none - request shape validation before any VASP run; judges no result
    if (
        not isinstance(value, list)
        or not value
        or any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value)
    ):
        _error(errors, field, "must_be_list_of_numbers")
        return None
    # bmd-criterion: none - request size limit before any VASP run; judges no result
    if len(value) > MAX_STARTING_MOMENTS:
        _error(errors, field, "too_large")
        return None
    if not all(math.isfinite(item) for item in value):
        _error(errors, field, "must_be_finite")
        return None
    return tuple(float(item) for item in value)


def _parse_custom_workflow(errors: list, value: Any) -> dict | None:
    custom = _closed_object(errors, value, "workflow.custom", CUSTOM_KEYS)
    if custom is None:
        return None
    stages = custom.get("stages")
    if not isinstance(stages, list) or not stages:
        _error(errors, "workflow.custom.stages", "must_be_nonempty_list")
        return None
    # bmd-criterion: none - input validation or input generation before any VASP run; judges no result
    if len(stages) > MAX_CUSTOM_STAGES:
        _error(errors, "workflow.custom.stages", "too_many_stages")
        return None
    parsed_stages = []
    for index, stage in enumerate(stages):
        field = f"workflow.custom.stages[{index}]"
        stage_object = _closed_object(errors, stage, field, STAGE_KEYS)
        if stage_object is None:
            continue
        for key in ("stage_type", "theory"):
            item = stage_object.get(key)
            if not isinstance(item, str) or not _IDENTIFIER.fullmatch(item):
                _error(errors, f"{field}.{key}", "must_be_identifier")
        modifiers = stage_object.get("modifiers", [])
        if (
            not isinstance(modifiers, list)
            or len(modifiers) > MAX_MODIFIERS
            or not all(isinstance(item, str) and _IDENTIFIER.fullmatch(item) for item in modifiers)
        ):
            _error(errors, f"{field}.modifiers", "must_be_identifier_list")
        options = stage_object.get("options", {})
        if not isinstance(options, dict):
            _error(errors, f"{field}.options", "must_be_object")
        parsed_stages.append(
            {
                "stage_type": stage_object.get("stage_type"),
                "theory": stage_object.get("theory"),
                "modifiers": list(modifiers) if isinstance(modifiers, list) else [],
                "options": dict(options) if isinstance(options, dict) else {},
            }
        )
    return {"stages": parsed_stages}


# --------------------------------------------------------------- execution

EXECUTION_KEYS = frozenset({"expected_plan_digest", "submit", "labels"})
LABEL_KEYS = frozenset({"campaign", "cell"})
_PLAN_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")


@dataclass(frozen=True)
class ExecutionRequest:
    plan: PlanRequest
    expected_plan_digest: str
    submit: bool
    labels: dict[str, str]


def parse_execution_request(document: Any) -> ExecutionRequest:
    """Validate a ``PUT /api/v1/attempts/{id}`` body.

    The body is a plan request (same fields and rules as ``POST /plans``) plus
    ``expected_plan_digest`` (required), ``submit`` (required boolean) and
    optional ``labels`` (``campaign`` and ``cell``, short identifiers).
    """

    errors: list[dict[str, str]] = []
    if not isinstance(document, dict):
        raise PlanRequestError([{"field": "", "problem": "must_be_object"}])
    for key in sorted(set(document) - TOP_LEVEL_KEYS - EXECUTION_KEYS, key=str):
        _error(errors, str(key), "unknown_field")

    expected = document.get("expected_plan_digest")
    if "expected_plan_digest" not in document:
        _error(errors, "expected_plan_digest", "required")
    elif not isinstance(expected, str) or not _PLAN_DIGEST.fullmatch(expected):
        _error(errors, "expected_plan_digest", "must_be_sha256_digest")

    submit = document.get("submit")
    if "submit" not in document:
        _error(errors, "submit", "required")
    elif not isinstance(submit, bool):
        _error(errors, "submit", "must_be_boolean")

    labels: dict[str, str] = {}
    if "labels" in document and document["labels"] is not None:
        label_object = _closed_object(errors, document["labels"], "labels", LABEL_KEYS)
        if label_object is not None:
            for key in sorted(LABEL_KEYS & set(label_object)):
                value = label_object[key]
                if not isinstance(value, str) or not _LABEL.fullmatch(value):
                    _error(errors, f"labels.{key}", "must_be_label")
                else:
                    labels[key] = value

    plan = None
    try:
        plan = parse_plan_request({key: document[key] for key in TOP_LEVEL_KEYS if key in document})
    except PlanRequestError as exc:
        errors.extend(exc.errors)

    if errors:
        raise PlanRequestError(errors)
    return ExecutionRequest(
        plan=plan,
        expected_plan_digest=expected,
        submit=submit,
        labels=labels,
    )


# ------------------------------------------------------ structure-search plans

SEARCH_PLAN_REQUEST_SCHEMA_VERSION = 1
SEARCH_TOP_LEVEL_KEYS = frozenset({"formula", "search", "expected_plan_digest"})
SEARCH_KEYS = frozenset(
    {"min_atoms", "max_atoms", "num_generations", "walltime", "random_seed", "excluded_nodes"}
)
# Optional search fields without a default: omitted, they leave the request,
# its identity and the plan exactly as before they existed.
# USPEX fixRndSeed: any non-zero integer (manual 4.11: default 0, example -2000);
# the signed 64-bit range is an input bound only (backend.structure_search.spec).
SEARCH_RANDOM_SEED_MIN = -(2**63)
SEARCH_RANDOM_SEED_MAX = 2**63 - 1
SEARCH_EXCLUDED_NODES_MAX_CHARS = 256
MAX_FORMULA_CHARS = 64
# Request fields of the structure-based planner: a search starts from a formula.
SEARCH_NOT_ACCEPTED_TOP_LEVEL = frozenset({"structure", "workflow", "resources"})
# Search settings v1 fixes by policy (ambient pressure, the BMD r2SCAN standard,
# fixed composition, the BMD screening ladder and its k-point resolutions,
# population rules): a request may not set them.
SEARCH_FIXED_BY_POLICY = frozenset(
    {
        "external_pressure_gpa", "pressure", "theory", "spin_polarized", "magnetic", "magmom",
        "calculation_type", "kresol_start", "kpoints", "incar", "potcar", "encut",
        "population_size", "initial_population_size", "stop_criterion", "steps", "ladder",
    }
)


@dataclass(frozen=True)
class StructureSearchPlanRequestShape:
    formula: str
    search: dict[str, Any]
    expected_plan_digest: str | None


def parse_structure_search_plan_request(document: Any) -> StructureSearchPlanRequestShape:
    """Validate a ``POST /api/v1/structure-search-plans`` body (shape only).

    Request (``schema_version`` 1)::

        {
          "formula": "SiO2",                    # required chemical formula
          "search": {"min_atoms": int, "max_atoms": int,
                     "num_generations": int, "walltime": "H:MM:SS",
                     "random_seed": int,        # USPEX fixRndSeed, non-zero (may be negative)
                     "excluded_nodes": "compute-0-270"},
                                                # SLURM host list excluded in
                                                # addition to the deployment's
                                                # optional; every key optional;
                                                # an omitted key takes the default
                                                # (no seed, no extra exclusion)
          "expected_plan_digest": "sha256:..."  # optional; refused as stale if different
        }

    Whether the formula is readable and the search admissible is decided by
    BMD Compute's search planning (formula reader, spec, admission), never here.
    """

    errors: list[dict[str, str]] = []
    if not isinstance(document, dict):
        raise PlanRequestError([{"field": "", "problem": "must_be_object"}])
    for key in sorted(set(document) - SEARCH_TOP_LEVEL_KEYS, key=str):
        if key in SEARCH_NOT_ACCEPTED_TOP_LEVEL:
            _error(errors, str(key), "not_accepted_for_structure_search")
        elif key in SEARCH_FIXED_BY_POLICY:
            _error(errors, str(key), "fixed_by_bmd_policy")
        else:
            _error(errors, str(key), "unknown_field")

    formula = document.get("formula")
    if "formula" not in document:
        _error(errors, "formula", "required")
    elif not isinstance(formula, str) or not formula.strip():
        _error(errors, "formula", "must_be_nonempty_string")
    elif len(formula) > MAX_FORMULA_CHARS:
        _error(errors, "formula", "too_long")
    elif any(ord(character) < 32 for character in formula):
        _error(errors, "formula", "invalid_characters")

    search: dict[str, Any] = {}
    if "search" in document and document["search"] is not None:
        value = document["search"]
        if not isinstance(value, dict):
            _error(errors, "search", "must_be_object")
        else:
            for key in sorted(set(value) - SEARCH_KEYS, key=str):
                problem = "fixed_by_bmd_policy" if key in SEARCH_FIXED_BY_POLICY else "unknown_field"
                _error(errors, f"search.{key}", problem)
            for key in ("min_atoms", "max_atoms", "num_generations"):
                if key in value:
                    if not _strict_int(value[key]) or value[key] <= 0:
                        _error(errors, f"search.{key}", "must_be_positive_integer")
                    else:
                        search[key] = value[key]
            if "walltime" in value:
                if not isinstance(value["walltime"], str) or not _WALLTIME.fullmatch(value["walltime"]):
                    _error(errors, "search.walltime", "must_be_hh_mm_ss")
                else:
                    search["walltime"] = value["walltime"]
            if "random_seed" in value and value["random_seed"] is not None:
                seed = value["random_seed"]
                if not _strict_int(seed) or seed == 0 or not SEARCH_RANDOM_SEED_MIN <= seed <= SEARCH_RANDOM_SEED_MAX:
                    _error(errors, "search.random_seed", "must_be_nonzero_64_bit_integer")
                else:
                    search["random_seed"] = seed
            if "excluded_nodes" in value and value["excluded_nodes"] is not None:
                nodes = value["excluded_nodes"]
                if (
                    not isinstance(nodes, str)
                    or not nodes.strip()
                    or len(nodes) > SEARCH_EXCLUDED_NODES_MAX_CHARS
                    or any(ord(character) < 33 for character in nodes)
                ):
                    _error(errors, "search.excluded_nodes", "must_be_slurm_hostlist_string")
                else:
                    search["excluded_nodes"] = nodes

    expected = None
    if "expected_plan_digest" in document and document["expected_plan_digest"] is not None:
        expected = document["expected_plan_digest"]
        if not isinstance(expected, str) or not _PLAN_DIGEST.fullmatch(expected):
            _error(errors, "expected_plan_digest", "must_be_sha256_digest")

    if errors:
        raise PlanRequestError(errors)
    return StructureSearchPlanRequestShape(
        formula=formula,
        search=search,
        expected_plan_digest=expected,
    )


def parse_structure_search_attempt_request(document: Any) -> StructureSearchPlanRequestShape:
    """Validate a ``PUT /api/v1/structure-search-attempts/{id}`` body.

    The same body as ``POST /structure-search-plans``, with
    ``expected_plan_digest`` required. Submission is not available: a
    ``submit`` field is refused.
    """

    errors: list[dict[str, str]] = []
    if not isinstance(document, dict):
        raise PlanRequestError([{"field": "", "problem": "must_be_object"}])
    rest = dict(document)
    if "submit" in rest:
        rest.pop("submit")
        _error(errors, "submit", "submission_not_available")
    shape = None
    try:
        shape = parse_structure_search_plan_request(rest)
    except PlanRequestError as exc:
        errors.extend(exc.errors)
    if "expected_plan_digest" not in document or document.get("expected_plan_digest") is None:
        _error(errors, "expected_plan_digest", "required")
    if errors:
        raise PlanRequestError(errors)
    return shape


@dataclass(frozen=True)
class StructureSearchStagingRequestShape:
    expected_plan_digest: str


def parse_structure_search_staging_request(document: Any) -> StructureSearchStagingRequestShape:
    """Validate a ``PUT /api/v1/structure-search-attempts/{id}/staging`` body.

    ``{"expected_plan_digest": "sha256:..."}``: the digest of the attempt's
    frozen plan, as returned when it was prepared. Nothing else is accepted;
    in particular there is no ``submit``.
    """

    errors: list[dict[str, str]] = []
    if not isinstance(document, dict):
        raise PlanRequestError([{"field": "", "problem": "must_be_object"}])
    for key in sorted(set(document) - {"expected_plan_digest"}, key=str):
        _error(errors, str(key), "submission_not_available" if key == "submit" else "unknown_field")
    expected = document.get("expected_plan_digest")
    if "expected_plan_digest" not in document or expected is None:
        _error(errors, "expected_plan_digest", "required")
    elif not isinstance(expected, str) or not _PLAN_DIGEST.fullmatch(expected):
        _error(errors, "expected_plan_digest", "must_be_sha256_digest")
    if errors:
        raise PlanRequestError(errors)
    return StructureSearchStagingRequestShape(expected_plan_digest=expected)


@dataclass(frozen=True)
class StructureSearchPromotionRequestShape:
    expected_plan_digest: str
    resources_sha256: str


def parse_structure_search_promotion_request(document: Any) -> StructureSearchPromotionRequestShape:
    """Validate a ``PUT /api/v1/structure-search-attempts/{id}/promotion`` body.

    ``{"expected_plan_digest": "sha256:...", "resource_acknowledgement":
    {"acknowledged": true, "resources_sha256": "sha256:..."}}``: the attempt's
    plan digest and an explicit acknowledgement of exactly the provisional
    resource request the attempt reports (``resources.resources_sha256``).
    Nothing else is accepted; in particular there is no ``submit``.
    """

    errors: list[dict[str, str]] = []
    if not isinstance(document, dict):
        raise PlanRequestError([{"field": "", "problem": "must_be_object"}])
    for key in sorted(set(document) - {"expected_plan_digest", "resource_acknowledgement"}, key=str):
        _error(errors, str(key), "submission_not_available" if key == "submit" else "unknown_field")
    expected = document.get("expected_plan_digest")
    if "expected_plan_digest" not in document or expected is None:
        _error(errors, "expected_plan_digest", "required")
    elif not isinstance(expected, str) or not _PLAN_DIGEST.fullmatch(expected):
        _error(errors, "expected_plan_digest", "must_be_sha256_digest")
    acknowledgement = document.get("resource_acknowledgement")
    resources_sha256 = None
    if not isinstance(acknowledgement, dict):
        _error(errors, "resource_acknowledgement", "required" if acknowledgement is None else "must_be_object")
    else:
        for key in sorted(set(acknowledgement) - {"acknowledged", "resources_sha256"}, key=str):
            _error(errors, f"resource_acknowledgement.{key}", "unknown_field")
        if acknowledgement.get("acknowledged") is not True:
            _error(errors, "resource_acknowledgement.acknowledged", "must_be_true")
        resources_sha256 = acknowledgement.get("resources_sha256")
        if not isinstance(resources_sha256, str) or not _PLAN_DIGEST.fullmatch(resources_sha256):
            _error(errors, "resource_acknowledgement.resources_sha256", "must_be_sha256_digest")
    if errors:
        raise PlanRequestError(errors)
    return StructureSearchPromotionRequestShape(expected_plan_digest=expected, resources_sha256=resources_sha256)


_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class StructureSearchSubmissionRequestShape:
    expected_plan_digest: str
    job_script_sha256: str
    resources_sha256: str


def parse_structure_search_submission_request(document: Any) -> StructureSearchSubmissionRequestShape:
    """Validate a ``PUT /api/v1/structure-search-attempts/{id}/submission`` body.

    ``{"expected_plan_digest": "sha256:...", "job_script_sha256": "<64 hex>",
    "resource_acknowledgement": {"acknowledged": true, "resources_sha256":
    "sha256:..."}}``: the attempt's plan digest, the job script it was promoted
    with, and again the explicit acknowledgement of exactly its resource
    request. Nothing else is accepted.
    """

    errors: list[dict[str, str]] = []
    if not isinstance(document, dict):
        raise PlanRequestError([{"field": "", "problem": "must_be_object"}])
    allowed = {"expected_plan_digest", "job_script_sha256", "resource_acknowledgement"}
    for key in sorted(set(document) - allowed, key=str):
        _error(errors, str(key), "unknown_field")
    expected = document.get("expected_plan_digest")
    if not isinstance(expected, str) or not _PLAN_DIGEST.fullmatch(expected):
        _error(errors, "expected_plan_digest", "required" if expected is None else "must_be_sha256_digest")
    script = document.get("job_script_sha256")
    if not isinstance(script, str) or not _SHA256_HEX.fullmatch(script):
        _error(errors, "job_script_sha256", "required" if script is None else "must_be_sha256_hex")
    acknowledgement = document.get("resource_acknowledgement")
    resources_sha256 = None
    if not isinstance(acknowledgement, dict):
        _error(errors, "resource_acknowledgement", "required" if acknowledgement is None else "must_be_object")
    else:
        for key in sorted(set(acknowledgement) - {"acknowledged", "resources_sha256"}, key=str):
            _error(errors, f"resource_acknowledgement.{key}", "unknown_field")
        if acknowledgement.get("acknowledged") is not True:
            _error(errors, "resource_acknowledgement.acknowledged", "must_be_true")
        resources_sha256 = acknowledgement.get("resources_sha256")
        if not isinstance(resources_sha256, str) or not _PLAN_DIGEST.fullmatch(resources_sha256):
            _error(errors, "resource_acknowledgement.resources_sha256", "must_be_sha256_digest")
    if errors:
        raise PlanRequestError(errors)
    return StructureSearchSubmissionRequestShape(expected_plan_digest=expected, job_script_sha256=script,
                                                 resources_sha256=resources_sha256)


_JOB_ID = re.compile(r"^[0-9]{1,20}$")


@dataclass(frozen=True)
class StructureSearchRemoteRecordRequestShape:
    expected_plan_digest: str
    job_id: str


def parse_structure_search_remote_record_request(document: Any) -> StructureSearchRemoteRecordRequestShape:
    """Validate a ``PUT /api/v1/structure-search-attempts/{id}/submission/remote-record`` body.

    ``{"expected_plan_digest": "sha256:...", "job_id": "<digits>"}``: the
    attempt's plan digest and the SLURM job ID its record already holds.
    Nothing else is accepted.
    """

    errors: list[dict[str, str]] = []
    if not isinstance(document, dict):
        raise PlanRequestError([{"field": "", "problem": "must_be_object"}])
    for key in sorted(set(document) - {"expected_plan_digest", "job_id"}, key=str):
        _error(errors, str(key), "unknown_field")
    expected = document.get("expected_plan_digest")
    if not isinstance(expected, str) or not _PLAN_DIGEST.fullmatch(expected):
        _error(errors, "expected_plan_digest", "required" if expected is None else "must_be_sha256_digest")
    job_id = document.get("job_id")
    if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
        _error(errors, "job_id", "required" if job_id is None else "must_be_slurm_job_id")
    if errors:
        raise PlanRequestError(errors)
    return StructureSearchRemoteRecordRequestShape(expected_plan_digest=expected, job_id=job_id)


@dataclass(frozen=True)
class StructureSearchCancellationRequestShape:
    expected_plan_digest: str
    job_id: str


def parse_structure_search_cancellation_request(document: Any) -> StructureSearchCancellationRequestShape:
    """Validate a ``PUT /api/v1/structure-search-attempts/{id}/cancellation`` body.

    ``{"expected_plan_digest": "sha256:...", "job_id": "<digits>", "confirm":
    true}``: the attempt's plan digest, the exact SLURM job ID recorded for it,
    and an explicit confirmation. Nothing else is accepted.
    """

    errors: list[dict[str, str]] = []
    if not isinstance(document, dict):
        raise PlanRequestError([{"field": "", "problem": "must_be_object"}])
    for key in sorted(set(document) - {"expected_plan_digest", "job_id", "confirm"}, key=str):
        _error(errors, str(key), "unknown_field")
    expected = document.get("expected_plan_digest")
    if not isinstance(expected, str) or not _PLAN_DIGEST.fullmatch(expected):
        _error(errors, "expected_plan_digest", "required" if expected is None else "must_be_sha256_digest")
    job_id = document.get("job_id")
    if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
        _error(errors, "job_id", "required" if job_id is None else "must_be_slurm_job_id")
    if document.get("confirm") is not True:
        _error(errors, "confirm", "must_be_true")
    if errors:
        raise PlanRequestError(errors)
    return StructureSearchCancellationRequestShape(expected_plan_digest=expected, job_id=job_id)
