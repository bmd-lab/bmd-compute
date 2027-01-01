"""BMD Standard Geometry Relaxation Protocol v2 (``bmd_compute.geometry_relaxation/2``).

Version 2 (v2.0.0) is version 1 without the adaptive geometry convergence,
without the one-relaxation-per-workflow limit and without the
species-dependent plane-wave cutoff (all below). Stored workflows of
version 1 still validate when their results are read
(``STORED_PROTOCOL_VERSIONS``); new plans and clients use version 2.

The protocol is used by the BMD functions that keep a semi-local relaxation
as a signed exception to the r2SCAN standard: phonons and the Custom chains,
in PBEsol since the PBEsol amendment (r2SCAN spec section 13; v2.0.0 ran
them in PBE). The HSE06 DOS and band structure used it until r2SCAN spec PR 7. It is two Geometry
Optimisation stages with the same Hamiltonian and POTCARs; the second starts
from the first's structure and magnetic moments with a newly constructed
plane-wave basis (no WAVECAR or CHGCAR is carried over):

* pass 1: EDIFF = 1e-6, EDIFFG = -0.01 eV/A;
* pass 2: EDIFF = 1e-7, EDIFFG = -0.001 eV/A.

Both passes use ISMEAR = 0, SIGMA = 0.20 eV, IBRION = 2, ISIF = 3 (ISIF = 2
for the explicit fixed-cell ``ions_only`` modifier), PREC = Accurate,
LREAL = False, LASPH = True, no ADDGRID (as the phonon displacement
calculations), the existing k-point density, and no Custodian
LargeSigmaHandler. Physical modifiers (spin, DFT+U, dispersion, theory) are
carried unchanged by the stages themselves.

**Plane-wave cutoff.** Every stage BMD writes runs at the BMD standard's
common settings, ENCUT 680 eV and ENAUG 1360 eV with LORBIT 11
(``bmd_standard.COMMON_INCAR``; Lee Burton, 28 Dec 2026: "i want the vasp
settings to be consistent across all bmd functions"). v1.11.0 used the
species-dependent ``bmd_compute.plane_wave_cutoff/1``,
``ceil(1.3 x max ENMAX / 50 eV) x 50 eV``, frozen per stage at planning;
stored records of it still validate (:func:`_validate_v111_cutoff_record`).

**POTCAR identity record** (``POTCAR_RECORD_OPTION_KEY``). Every Geometry
Optimisation, Static Energy and phonon force stage that is not an r2SCAN
standard job carries, frozen at planning, the identity of the POTCARs its
generator selects (symbol, TITEL, ENMAX, SHA-256, from the versioned metadata
generated from the POWER library, ``potcar_enmax_metadata``). It decides no
setting. The run checks it against the POTCAR files VASP reads before any
stage starts (:func:`runtime_potcar_check`), and a phonon force stage must
carry the same record as the relaxation that produced its structure.

Custom workflows keep their explicit stages: an unmarked Custom Geometry
Optimisation keeps its single-stage convergence (pass-1 values, or pass-2
values when it feeds a phonon force stage). The canonical pair can be
requested in a Custom workflow with the ``geometry_relaxation`` stage option
(see :func:`protocol_option`).

v1.11.0 and earlier also froze the BMD Adaptive Geometry Relaxation
(``bmd_compute.geometry_convergence/1``) onto the final pass; v2.0.0 removed
it (VASP's own convergence decides). Its stored records are read by
``backend.calculations.geometry_convergence``.
"""

from __future__ import annotations

import json
import math
from decimal import ROUND_CEILING, Decimal
from functools import lru_cache
from typing import Any, Mapping, Sequence

from backend.calculations.models import Modifier, StageSpec, StageType, WorkflowSpec
from backend.calculations.potcar_enmax_metadata import (
    DEFAULT_SYMBOL_SET,
    METADATA_SCHEMA,
    METADATA_SCHEMA_VERSION,
    metadata_digest,
    metadata_path,
    potcar_identity,
    validate_metadata,
)

PROTOCOL_ID = "bmd_compute.geometry_relaxation"
PROTOCOL_VERSION = 2
# Versions a stored workflow may carry (results of v1.11.0-and-earlier runs
# are read through the same validation); only PROTOCOL_VERSION is planned.
STORED_PROTOCOL_VERSIONS = frozenset({1, PROTOCOL_VERSION})
PROTOCOL_OPTION_KEY = "geometry_relaxation"

POTCAR_RECORD_OPTION_KEY = "potcar_identity"
POTCAR_RECORD_SCHEMA = "bmd_compute.potcar_identity"
POTCAR_RECORD_SCHEMA_VERSION = 1

# v1.11.0's species-dependent cutoff record, read from stored workflows only.
V111_CUTOFF_OPTION_KEY = "plane_wave_cutoff"
_V111_CUTOFF_RULE = {"id": "bmd_compute.plane_wave_cutoff", "version": 1}
_V111_CUTOFF_SAFETY_FACTOR = "1.3"
_V111_CUTOFF_INCREMENT_EV = 50

PASS_CONVERGENCE = {
    1: {"EDIFF": 1e-6, "EDIFFG": -0.01},
    2: {"EDIFF": 1e-7, "EDIFFG": -0.001},
}
# Settings shared by every relaxation pass. ``None`` removes the tag
# (ADDGRID is not used by the phonon displacement calculations either).
COMMON_RELAX_SETTINGS = {
    "ISMEAR": 0,
    "SIGMA": 0.2,
    "IBRION": 2,
    "ISIF": 3,
    "PREC": "Accurate",
    "LREAL": False,
    "LASPH": True,
    "ADDGRID": None,
}
from backend.calculations.custodian_policy import (  # noqa: E402
    RELAX_HANDLER_EXCLUSIONS as RELAX_CUSTODIAN_HANDLER_EXCLUSIONS,
)

_RECORD_STAGE_TYPES = frozenset({StageType.RELAX, StageType.PHONON_FORCES, StageType.STATIC})


def _validation_error(message: str, *, suggestion: str, code: str, **diagnostic):
    from backend.calculations.registry import CalculationValidationError

    return CalculationValidationError(
        message,
        suggestion=suggestion,
        diagnostic={"code": code, **diagnostic},
    )


def _is_r2scan_standard_job(stage: StageSpec) -> bool:
    from backend.calculations.r2scan_standard import implicit_job

    return implicit_job(stage) is not None


# --------------------------------------------------------------------------
# Protocol stages
# --------------------------------------------------------------------------


def protocol_option(pass_number: int) -> dict[str, Any]:
    """Stage options marking pass ``pass_number`` of the canonical relaxation."""

    return {PROTOCOL_OPTION_KEY: {"protocol": PROTOCOL_ID, "version": PROTOCOL_VERSION, "pass": int(pass_number)}}


def protocol_relaxation_stages(theory=None, modifiers=()) -> list[StageSpec]:
    """The two Geometry Optimisation stages of the canonical relaxation."""

    from backend.calculations.models import BASE_THEORY

    # PBEsol, the semi-local base (r2SCAN spec section 13; v2.0.0: PBE).
    theory = theory or BASE_THEORY
    return [
        StageSpec(StageType.RELAX, theory, frozenset(modifiers), options=protocol_option(1)),
        StageSpec(StageType.RELAX, theory, frozenset(modifiers), options=protocol_option(2)),
    ]


def stage_protocol_pass(stage: StageSpec) -> int | None:
    value = dict(stage.options or {}).get(PROTOCOL_OPTION_KEY)
    if isinstance(value, Mapping):
        number = value.get("pass")
        return number if number in PASS_CONVERGENCE else None
    return None


def stage_potcar_record(stage: StageSpec) -> dict[str, Any] | None:
    """The stage's POTCAR identity record, or a stored v1.11.0 cutoff record."""

    options = dict(stage.options or {})
    for key in (POTCAR_RECORD_OPTION_KEY, V111_CUTOFF_OPTION_KEY):
        value = options.get(key)
        if isinstance(value, Mapping):
            return dict(value)
    return None


def _feeds_phonon_forces(workflow: WorkflowSpec, index: int) -> bool:
    stages = workflow.stages
    return (
        stages[index].stage_type is StageType.RELAX
        and index + 1 < len(stages)
        and stages[index + 1].stage_type is StageType.PHONON_FORCES
    )


def relaxation_pass_role(workflow: WorkflowSpec, index: int) -> int:
    """Convergence role of a Geometry Optimisation stage (1 or 2).

    A protocol stage uses its marked pass. An unmarked (Custom) stage keeps
    its single-stage convergence: pass-2 values when it feeds a phonon force
    stage (the former phonon-grade relaxation), pass-1 values otherwise.
    """

    marked = stage_protocol_pass(workflow.stages[index])
    if marked is not None:
        return marked
    return 2 if _feeds_phonon_forces(workflow, index) else 1


def is_protocol_relaxation(workflow: WorkflowSpec, index: int) -> bool:
    """Whether stage ``index`` is a Geometry Optimisation this protocol builds.

    Every Geometry Optimisation except the r2SCAN standard's own jobs, which
    run MP24's settings unmodified.
    """

    stage = workflow.stages[index]
    return stage.stage_type is StageType.RELAX and not _is_r2scan_standard_job(stage)


def relaxation_incar_settings(workflow: WorkflowSpec, index: int) -> dict[str, Any]:
    """INCAR settings of a protocol Geometry Optimisation stage (``{}`` otherwise)."""

    if not is_protocol_relaxation(workflow, index):
        return {}
    settings = dict(COMMON_RELAX_SETTINGS)
    settings.update(PASS_CONVERGENCE[relaxation_pass_role(workflow, index)])
    return settings


def relaxation_stage_payload(workflow: WorkflowSpec, index: int) -> dict[str, Any] | None:
    """Methodology of one protocol relaxation stage (plan digest, previews)."""

    if not is_protocol_relaxation(workflow, index):
        return None
    from backend.calculations.bmd_standard import COMMON_INCAR

    marked = stage_protocol_pass(workflow.stages[index])
    return {
        "protocol": {"id": PROTOCOL_ID, "version": PROTOCOL_VERSION} if marked is not None else None,
        "pass": marked,
        "convergence_role": relaxation_pass_role(workflow, index),
        "convergence": dict(PASS_CONVERGENCE[relaxation_pass_role(workflow, index)]),
        "common_settings": {key: value for key, value in COMMON_RELAX_SETTINGS.items()},
        "bmd_standard_common_settings": dict(COMMON_INCAR),
        "custodian_excluded_handlers": list(RELAX_CUSTODIAN_HANDLER_EXCLUSIONS),
        "basis": "new plane-wave basis per stage (no WAVECAR or CHGCAR carried over)",
        "magnetic_moments": "inherited from the previous stage's relaxed structure",
    }


def protocol_payload() -> dict[str, Any]:
    """The protocol definition (documentation and methodology records)."""

    from backend.calculations.bmd_standard import COMMON_INCAR

    return {
        "id": PROTOCOL_ID,
        "version": PROTOCOL_VERSION,
        "passes": {str(number): dict(values) for number, values in PASS_CONVERGENCE.items()},
        "common_settings": dict(COMMON_RELAX_SETTINGS),
        "bmd_standard_common_settings": dict(COMMON_INCAR),
        "custodian_excluded_handlers": list(RELAX_CUSTODIAN_HANDLER_EXCLUSIONS),
        "stress": "diagnostic only (not a failure criterion)",
    }


def without_relaxation_options(workflow: WorkflowSpec) -> WorkflowSpec:
    """``workflow`` without protocol marks and POTCAR records (display and naming only).

    Stored v1.11.0-and-earlier workflows may also carry a cutoff record and a
    geometry-convergence record; they are dropped too.
    """

    from backend.calculations.geometry_convergence import OPTION_KEY as CONVERGENCE_OPTION_KEY

    dropped = (PROTOCOL_OPTION_KEY, POTCAR_RECORD_OPTION_KEY, V111_CUTOFF_OPTION_KEY, CONVERGENCE_OPTION_KEY)
    return WorkflowSpec(
        stages=[
            StageSpec(
                stage.stage_type,
                stage.theory,
                stage.modifiers,
                label=stage.label,
                options={key: value for key, value in dict(stage.options or {}).items() if key not in dropped},
            )
            for stage in workflow.stages
        ],
        label=workflow.label,
        recipe=workflow.recipe,
    )


# --------------------------------------------------------------------------
# POTCAR identity record
# --------------------------------------------------------------------------


def load_enmax_metadata(functional: str, symbol_set: str = DEFAULT_SYMBOL_SET) -> dict[str, Any]:
    """The committed POTCAR metadata for ``functional`` and ``symbol_set``; fails clearly if absent.

    ``symbol_set`` selects the file (``potcar_enmax_metadata.metadata_path``):
    the default is atomate2's generator symbols; structure searches use
    ``"mp24"`` (``structure_search.potcar.POTCAR_SYMBOL_SET``).
    """

    path = metadata_path(functional, symbol_set)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        raise _validation_error(
            f"BMD Compute has no POTCAR metadata for {functional}, so it cannot record "
            "which POTCAR datasets the calculation uses.",
            suggestion=(
                "Generate the metadata from the POWER POTCAR library with "
                "backend/calculations/potcar_enmax_metadata.py and deploy it."
            ),
            code="potcar_enmax_metadata_unavailable",
            functional=functional,
        ) from None
    return _parsed_metadata(text, functional)


@lru_cache(maxsize=8)
def _parsed_metadata(text: str, functional: str) -> dict[str, Any]:
    try:
        metadata = json.loads(text)
    except ValueError:
        metadata = None
    problems = validate_metadata(metadata, functional=functional)
    if problems:
        raise _validation_error(
            f"The POTCAR metadata for {functional} is invalid: " + "; ".join(problems) + ".",
            suggestion="Regenerate the metadata from the POWER POTCAR library.",
            code="potcar_enmax_metadata_invalid",
            functional=functional,
        )
    return metadata


def resolve_potcar_record(
    symbols: Sequence[str], *, functional: str, symbol_set: str = DEFAULT_SYMBOL_SET
) -> dict[str, Any]:
    """The frozen POTCAR identity record for the POTCAR symbols a generator selected.

    The identities come from the metadata file of ``symbol_set`` (see
    :func:`load_enmax_metadata`). The record names the set only when it is
    not the default.
    """

    metadata = load_enmax_metadata(functional, symbol_set)
    entries = metadata["potcars"]
    missing = [symbol for symbol in symbols if symbol not in entries]
    if not symbols or missing:
        raise _validation_error(
            "BMD Compute has no recorded identity for the POTCAR dataset(s) "
            + ", ".join(missing or ["(none selected)"])
            + f" ({functional}).",
            suggestion="Regenerate the POTCAR metadata from the POWER library.",
            code="potcar_enmax_missing",
            functional=functional,
            missing_symbols=list(missing),
        )
    potcars = [
        {
            "symbol": symbol,
            "TITEL": entries[symbol]["TITEL"],
            "ENMAX": float(entries[symbol]["ENMAX"]),
            "sha256": entries[symbol]["sha256"],
        }
        for symbol in symbols
    ]
    return {
        "schema": POTCAR_RECORD_SCHEMA,
        "schema_version": POTCAR_RECORD_SCHEMA_VERSION,
        "functional": functional,
        "potcars": potcars,
        "max_enmax_ev": max(item["ENMAX"] for item in potcars),
        "metadata": {
            "schema": METADATA_SCHEMA,
            "schema_version": METADATA_SCHEMA_VERSION,
            "digest": metadata_digest(metadata),
            "synthetic": bool(metadata.get("synthetic")),
            **({"symbol_set": symbol_set} if symbol_set != DEFAULT_SYMBOL_SET else {}),
        },
    }


def _stage_potcar_symbols(
    structure, stage: StageSpec, *, potcar_functional: str, symbol_set: str = DEFAULT_SYMBOL_SET
) -> list[str]:
    """POTCAR symbols the stage's executable generator selects (POTCAR.spec).

    Only the symbols are read here; the input-set warnings pymatgen emits are
    the generated inputs' own and are reported where those are generated.
    """

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _generated_potcar_symbols(
            structure, stage, potcar_functional=potcar_functional, symbol_set=symbol_set
        )


def _generated_potcar_symbols(
    structure, stage: StageSpec, *, potcar_functional: str, symbol_set: str = DEFAULT_SYMBOL_SET
) -> list[str]:

    from backend.calculations.potcar_record import input_set_potcar_symbols

    if stage.stage_type is StageType.PHONON_FORCES:
        from backend.workflows import build_phonon_force_input_set_generator_for_stage

        generator = build_phonon_force_input_set_generator_for_stage(
            stage, potcar_functional=potcar_functional, potcar_symbol_set=symbol_set
        )
    elif stage.stage_type is StageType.STATIC:
        from backend.workflows import (
            build_static_input_set_generator,
            dispersion_method_for_stage,
            frozen_dft_u_for_stage,
        )

        generator = build_static_input_set_generator(
            structure,
            theory=stage.theory,
            modifiers=stage.modifiers,
            potcar_functional=potcar_functional,
            potcar_symbol_set=symbol_set,
            dispersion_method=dispersion_method_for_stage(stage),
            frozen_dft_u=frozen_dft_u_for_stage(stage),
        )
    else:
        from backend.workflows import (
            build_relax_input_set_generator,
            dispersion_method_for_stage,
            frozen_dft_u_for_stage,
        )

        generator = build_relax_input_set_generator(
            structure,
            isif=2 if Modifier.IONS_ONLY in stage.modifiers else None,
            theory=stage.theory,
            modifiers=stage.modifiers,
            potcar_functional=potcar_functional,
            potcar_symbol_set=symbol_set,
            dispersion_method=dispersion_method_for_stage(stage),
            frozen_dft_u=frozen_dft_u_for_stage(stage),
        )
    return input_set_potcar_symbols(generator.get_input_set(structure, potcar_spec=True))


def freeze_potcar_records(
    structure,
    workflow: WorkflowSpec,
    *,
    potcar_functional: str,
    only_missing: bool = False,
) -> WorkflowSpec:
    """Return ``workflow`` with the POTCAR identity record on every relax/phonon/static stage.

    The r2SCAN standard's jobs carry none (MP24's own POTCAR choice, recorded
    in the plan's POTCAR record). ``only_missing`` keeps records a workflow
    already carries (for read-only tools given a recorded workflow); planning
    always resolves them afresh.
    """

    from backend.calculations.potcar_symbol_set import (
        reject_phonons_with_h_lanthanides,
        workflow_potcar_symbol_set,
    )

    if not only_missing:
        reject_phonons_with_h_lanthanides(structure, workflow)
    # One POTCAR table for the whole calculation (potcar_symbol_set).
    symbol_set = workflow_potcar_symbol_set(workflow)
    stages = []
    changed = False
    for stage in workflow.stages:
        if (
            # bmd-criterion: none - BMD's own record format check: refuses a malformed BMD file, judges no VASP result
            stage.stage_type not in _RECORD_STAGE_TYPES
            or _is_r2scan_standard_job(stage)
            or (only_missing and stage_potcar_record(stage) is not None)
        ):
            stages.append(stage)
            continue
        symbols = _stage_potcar_symbols(
            structure, stage, potcar_functional=potcar_functional, symbol_set=symbol_set
        )
        options = dict(stage.options or {})
        options[POTCAR_RECORD_OPTION_KEY] = resolve_potcar_record(
            symbols, functional=potcar_functional, symbol_set=symbol_set
        )
        stages.append(
            StageSpec(stage.stage_type, stage.theory, stage.modifiers, label=stage.label, options=options)
        )
        changed = True
    if not changed:
        return workflow
    return WorkflowSpec(stages=stages, label=workflow.label, recipe=workflow.recipe)


def require_potcar_record_functional(workflow: WorkflowSpec, potcar_functional: str) -> None:
    """Refuse to build stages whose POTCAR record is missing or names other POTCARs.

    A BMD Standard Geometry Relaxation stage is only ever built with the
    POTCAR record resolved at planning.
    """

    for index, stage in enumerate(workflow.stages):
        record = stage_potcar_record(stage)
        if record is None and stage_protocol_pass(stage) is not None:
            raise _validation_error(
                f"Stage {index + 1} is part of the BMD Standard Geometry Relaxation but has "
                "no recorded POTCAR datasets.",
                suggestion="Plan the calculation through BMD Compute, then try again.",
                code="potcar_record_missing",
            )
        if record is not None and record.get("functional") != potcar_functional:
            raise _validation_error(
                f"Stage {index + 1}'s POTCAR datasets were recorded for "
                f"{record.get('functional')} POTCARs, not {potcar_functional}.",
                suggestion="Rebuild the calculation, then try again.",
                code="potcar_record_functional_mismatch",
            )


# --------------------------------------------------------------------------
# Validation (called by backend.calculations.registry)
# --------------------------------------------------------------------------

_PROTOCOL_SUGGESTION = (
    "Use the BMD Geometry Relaxation as two consecutive Geometry Optimisation "
    "stages (pass 1, then pass 2) with identical settings, or remove the option."
)


def validate_stage_options(stage: StageSpec) -> None:
    options = dict(stage.options or {})

    if _is_r2scan_standard_job(stage):
        bmd_keys = sorted(
            key
            for key in (PROTOCOL_OPTION_KEY, POTCAR_RECORD_OPTION_KEY, V111_CUTOFF_OPTION_KEY)
            if key in options
        )
        if bmd_keys:
            # MP24's own settings apply to the r2SCAN standard's jobs
            # (EDIFFG -0.02); BMD's two-pass relaxation protocol would be ignored.
            raise _validation_error(
                "The BMD two-pass geometry relaxation options do not apply to the r2SCAN standard's "
                "jobs (its r2SCAN stages and its PBEsol pre-relaxation), which run the standard's "
                "own settings.",
                suggestion="Remove the BMD Geometry Relaxation option from this stage.",
                code="geometry_relaxation_option_on_r2scan_standard",
                options=bmd_keys,
            )
    if PROTOCOL_OPTION_KEY in options:
        value = options[PROTOCOL_OPTION_KEY]
        if (
            stage.stage_type is not StageType.RELAX
            or not isinstance(value, Mapping)
            or set(value) != {"protocol", "version", "pass"}
            or value.get("protocol") != PROTOCOL_ID
            or isinstance(value.get("version"), bool)
            or value.get("version") not in STORED_PROTOCOL_VERSIONS
            or isinstance(value.get("pass"), bool)
            or value.get("pass") not in PASS_CONVERGENCE
        ):
            raise _validation_error(
                "The BMD Geometry Relaxation option is only valid as "
                f"{{'protocol': '{PROTOCOL_ID}', 'version': {PROTOCOL_VERSION}, 'pass': 1 or 2}} "
                "on a Geometry Optimisation stage.",
                suggestion=_PROTOCOL_SUGGESTION,
                code="geometry_relaxation_option_invalid",
            )
    # bmd-criterion: none - BMD's own record format check: refuses a malformed BMD file, judges no VASP result
    if POTCAR_RECORD_OPTION_KEY in options and V111_CUTOFF_OPTION_KEY in options:
        raise _record_error("a stage carries one POTCAR record, not two")
    if POTCAR_RECORD_OPTION_KEY in options:
        _validate_potcar_record(stage, options[POTCAR_RECORD_OPTION_KEY])
    if V111_CUTOFF_OPTION_KEY in options:
        _validate_v111_cutoff_record(stage, options[V111_CUTOFF_OPTION_KEY])


def require_current_protocol_version(workflow: WorkflowSpec) -> None:
    """A client's workflow marks its passes with the current protocol version.

    Version 1 is accepted only on stored workflows (their results are read);
    a new calculation always runs version 2.
    """

    for index, stage in enumerate(workflow.stages):
        value = dict(stage.options or {}).get(PROTOCOL_OPTION_KEY)
        if isinstance(value, Mapping) and value.get("version") != PROTOCOL_VERSION:
            raise _validation_error(
                f"Stage {index + 1} asks for version {value.get('version')} of the BMD Geometry "
                f"Relaxation; new calculations use version {PROTOCOL_VERSION}.",
                suggestion=f"Use {{'protocol': '{PROTOCOL_ID}', 'version': {PROTOCOL_VERSION}, 'pass': 1 or 2}}, "
                "or reload the page.",
                code="geometry_relaxation_version_not_current",
            )


def _record_error(detail: str):
    return _validation_error(
        f"The POTCAR record of this stage is invalid ({detail}).",
        suggestion="Rebuild the calculation, then try again.",
        code="potcar_record_invalid",
    )


def _recorded_enmax(stage: StageSpec, record: Any) -> list[float]:
    """ENMAX values of a well-formed record's POTCAR entries."""

    # bmd-criterion: none - BMD's own record format check: refuses a malformed BMD file, judges no VASP result
    if stage.stage_type not in _RECORD_STAGE_TYPES:
        raise _record_error("only Geometry Optimisation, phonon force and Static Energy stages carry one")
    if not isinstance(record, Mapping):
        raise _record_error("not an object")
    potcars = record.get("potcars")
    if not isinstance(potcars, list) or not potcars:
        raise _record_error("no POTCAR datasets")
    enmax = []
    for item in potcars:
        if (
            not isinstance(item, Mapping)
            or not isinstance(item.get("symbol"), str)
            or isinstance(item.get("ENMAX"), bool)
            or not isinstance(item.get("ENMAX"), (int, float))
            or not math.isfinite(float(item["ENMAX"]))
            or float(item["ENMAX"]) <= 0
        ):
            raise _record_error("malformed POTCAR entry")
        enmax.append(float(item["ENMAX"]))
    return enmax


def _validate_potcar_record(stage: StageSpec, record: Any) -> None:
    enmax = _recorded_enmax(stage, record)
    if (
        # bmd-criterion: none - BMD's own record format check: refuses a malformed BMD file, judges no VASP result
        record.get("schema") != POTCAR_RECORD_SCHEMA
        or record.get("schema_version") != POTCAR_RECORD_SCHEMA_VERSION
    ):
        raise _record_error("unknown schema")
    if not isinstance(record.get("functional"), str):
        raise _record_error("no functional")
    if record.get("max_enmax_ev") != max(enmax):
        raise _record_error("max_enmax_ev does not follow from the recorded ENMAX values")


def _validate_v111_cutoff_record(stage: StageSpec, record: Any) -> None:
    """A stored v1.11.0 ``plane_wave_cutoff/1`` record, read with its results."""

    enmax = _recorded_enmax(stage, record)
    # bmd-criterion: none - BMD's own record format check: refuses a malformed BMD file, judges no VASP result
    if record.get("rule") != _V111_CUTOFF_RULE:
        raise _record_error("unknown rule")
    if (
        # bmd-criterion: none - BMD's own record format check: refuses a malformed BMD file, judges no VASP result
        record.get("safety_factor") != float(_V111_CUTOFF_SAFETY_FACTOR)
        or record.get("increment_ev") != _V111_CUTOFF_INCREMENT_EV
    ):
        raise _record_error("rule parameters differ")
    scaled = Decimal(repr(max(enmax))) * Decimal(_V111_CUTOFF_SAFETY_FACTOR)
    steps = (scaled / Decimal(_V111_CUTOFF_INCREMENT_EV)).to_integral_value(rounding=ROUND_CEILING)
    if record.get("ENCUT") != int(steps) * _V111_CUTOFF_INCREMENT_EV or record.get("max_enmax_ev") != max(enmax):
        raise _record_error("ENCUT does not follow from the recorded ENMAX values")


def validate_workflow(workflow: WorkflowSpec) -> None:
    """Protocol pairing, and one set of POTCARs for a relaxation and its forces."""

    stages = workflow.stages
    for index, stage in enumerate(stages):
        marked = stage_protocol_pass(stage)
        if marked == 1:
            following = stages[index + 1] if index + 1 < len(stages) else None
            if following is None or stage_protocol_pass(following) != 2 or not _same_relaxation(stage, following):
                raise _validation_error(
                    f"Stage {index + 1} is pass 1 of the BMD Geometry Relaxation but is not "
                    "directly followed by its pass 2 with identical settings.",
                    suggestion=_PROTOCOL_SUGGESTION,
                    code="geometry_relaxation_pairing_invalid",
                )
        elif marked == 2:
            previous = stages[index - 1] if index > 0 else None
            if previous is None or stage_protocol_pass(previous) != 1:
                raise _validation_error(
                    f"Stage {index + 1} is pass 2 of the BMD Geometry Relaxation but does not "
                    "directly follow its pass 1.",
                    suggestion=_PROTOCOL_SUGGESTION,
                    code="geometry_relaxation_pairing_invalid",
                )
        if stage.stage_type is StageType.PHONON_FORCES and index > 0:
            if stage_potcar_record(stages[index - 1]) != stage_potcar_record(stage):
                raise _validation_error(
                    "The phonon force calculations must use the same POTCAR datasets "
                    "as the Geometry Optimisation that produced their structure.",
                    suggestion="Rebuild the calculation, then try again.",
                    code="phonon_potcar_mismatch",
                )


def _same_relaxation(first: StageSpec, second: StageSpec) -> bool:
    # A stored v1.11.0-and-earlier pass 2 also carries its geometry-convergence
    # record; it is not a setting of the relaxation.
    from backend.calculations.geometry_convergence import OPTION_KEY as CONVERGENCE_OPTION_KEY

    def comparable(stage: StageSpec):
        options = {
            key: value
            for key, value in dict(stage.options or {}).items()
            if key not in (PROTOCOL_OPTION_KEY, CONVERGENCE_OPTION_KEY)
        }
        return (stage.theory, frozenset(stage.modifiers), json.dumps(options, sort_keys=True, default=str))

    return comparable(first) == comparable(second)


# --------------------------------------------------------------------------
# Run time: the recorded POTCAR identities against the files VASP will read
# --------------------------------------------------------------------------


def recorded_potcars(flow_spec: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Every POTCAR identity recorded by the POTCAR (or v1.11.0 cutoff) records of ``flow_spec``."""

    workflow = dict((flow_spec or {}).get("workflow_spec") or {})
    recorded: dict[str, dict[str, Any]] = {}
    for stage in workflow.get("stages") or ():
        options = dict((stage or {}).get("options") or {})
        for key in (POTCAR_RECORD_OPTION_KEY, V111_CUTOFF_OPTION_KEY):
            record = options.get(key)
            if not isinstance(record, Mapping):
                continue
            for item in record.get("potcars") or ():
                if isinstance(item, Mapping) and isinstance(item.get("symbol"), str):
                    recorded[item["symbol"]] = {
                        "functional": record.get("functional"),
                        "TITEL": item.get("TITEL"),
                        "ENMAX": item.get("ENMAX"),
                        "sha256": item.get("sha256"),
                    }
    return recorded


def _default_potcar_loader(symbol: str, functional: str):
    from pymatgen.io.vasp.inputs import PotcarSingle

    return PotcarSingle.from_symbol_and_functional(symbol, functional)


def runtime_potcar_check(flow_spec: Mapping[str, Any] | None, *, potcar_loader=None) -> dict[str, Any]:
    """Compare the recorded POTCAR identities with the datasets VASP will read.

    Returns ``{"status": "not_applicable" | "passed" | "failed", "potcars":
    [...], "problems": [...]}``. Workflows without POTCAR records (recorded
    before the records existed, or of r2SCAN standard jobs only) are not
    applicable.
    """

    recorded = recorded_potcars(flow_spec)
    if not recorded:
        return {"status": "not_applicable", "potcars": [], "problems": []}
    loader = potcar_loader or globals()["_default_potcar_loader"]
    problems: list[str] = []
    checked = []
    for symbol in sorted(recorded):
        expected = recorded[symbol]
        try:
            actual = potcar_identity(loader(symbol, expected["functional"]))
        except Exception as exc:  # noqa: BLE001 - reported as a parity problem
            problems.append(f"POTCAR {symbol} ({expected['functional']}) could not be read: {type(exc).__name__}: {exc}")
            continue
        differences = [
            key
            for key in ("TITEL", "ENMAX", "sha256")
            if (float(actual[key]) != float(expected[key]) if key == "ENMAX" else actual[key] != expected[key])
        ]
        if differences:
            problems.append(
                f"POTCAR {symbol} differs from the dataset recorded at planning "
                f"({', '.join(differences)}): recorded ENMAX {expected['ENMAX']}, "
                f"installed ENMAX {actual['ENMAX']}"
            )
        checked.append({"symbol": symbol, **actual})
    return {"status": "failed" if problems else "passed", "potcars": checked, "problems": problems}


__all__ = [
    "COMMON_RELAX_SETTINGS",
    "PASS_CONVERGENCE",
    "POTCAR_RECORD_OPTION_KEY",
    "POTCAR_RECORD_SCHEMA",
    "POTCAR_RECORD_SCHEMA_VERSION",
    "PROTOCOL_ID",
    "PROTOCOL_OPTION_KEY",
    "PROTOCOL_VERSION",
    "STORED_PROTOCOL_VERSIONS",
    "RELAX_CUSTODIAN_HANDLER_EXCLUSIONS",
    "V111_CUTOFF_OPTION_KEY",
    "freeze_potcar_records",
    "is_protocol_relaxation",
    "load_enmax_metadata",
    "protocol_option",
    "protocol_payload",
    "protocol_relaxation_stages",
    "recorded_potcars",
    "relaxation_incar_settings",
    "relaxation_pass_role",
    "relaxation_stage_payload",
    "require_current_protocol_version",
    "require_potcar_record_functional",
    "resolve_potcar_record",
    "runtime_potcar_check",
    "stage_potcar_record",
    "stage_protocol_pass",
    "validate_stage_options",
    "validate_workflow",
    "without_relaxation_options",
]
