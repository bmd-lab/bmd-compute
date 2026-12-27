from __future__ import annotations

import bz2
import gzip
import lzma
import math
import os
import re
import time
import traceback
from typing import Any


BAND_STRUCTURE_INITIAL_YAXIS_RANGE = [-10, 10]
# vasprun.xml of the final Geometry Optimisation stage when the reported stage
# is a later one (for example the static of Relaxed Energy).
GEOMETRY_RELAXATION_VASPRUN_KEY = "geometry_relaxation_vasprun"
# The adaptive geometry-convergence record (geometry_convergence.json).
GEOMETRY_CONVERGENCE_RECORD_KEY = "geometry_convergence_record"
GEOMETRY_CONVERGENCE_RECORD_SCHEMA = "bmd_compute.geometry_convergence_record"
# The only record version this parser reads (never inferred or defaulted).
GEOMETRY_CONVERGENCE_RECORD_SCHEMA_VERSION = 1
# Indicative reference levels of the residual-stress diagnostic (kbar). With
# dV/V ~ P/B, 1 kbar is ~0.1 % in volume for B = 100 GPa. They classify the
# diagnostic only; they never fail a calculation.
RESIDUAL_STRESS_REFERENCE_KBAR = {"pressure": 1.0, "max_component": 2.0, "review_above": 5.0}
FINAL_PASS_VOLUME_CHANGE_REVIEW_PERCENT = 0.5
# Termination and convergence as reported by VASP in OUTCAR (diagnostics only;
# not an independent validation and not used to accept a calculation).
# What VASP itself writes to OUTCAR (unchanged from VASP 5.2 to 6.3):
# - each ionic step's SCF loop prints EDIFF_REACHED before that step's
#   IONIC_STEP energy block, and prints nothing when it stops at NELM;
# - a relaxation (IBRION 1-3) prints IONIC_CONVERGED when EDIFFG is met;
# - NORMAL_TERMINATION opens the timing block written when VASP exits normally,
#   including after a soft stop (STOPCAR).
# Linear-response loops (LEPSILON, DFPT) print further EDIFF_REACHED lines after
# the last ionic step; only lines before an ionic step's energy block count.
OUTCAR_EDIFF_REACHED = b"aborting loop because EDIFF is reached"
OUTCAR_IONIC_STEP = b"FREE ENERGIE OF THE ION-ELECTRON SYSTEM"
OUTCAR_IONIC_CONVERGED = b"reached required accuracy - stopping structural energy minimisation"
OUTCAR_NORMAL_TERMINATION = b"General timing and accounting informations for this job"
OUTCAR_HEADER = b" vasp."
_OUTCAR_MARKERS = (OUTCAR_EDIFF_REACHED, OUTCAR_IONIC_STEP, OUTCAR_IONIC_CONVERGED, OUTCAR_NORMAL_TERMINATION)
_OUTCAR_READ_BYTES = 1 << 20
_OUTCAR_HEADER_BYTES = 4096
# IBRION values of an ionic relaxation (quasi-Newton, conjugate gradient, damped MD).
RELAXATION_IBRION = (1, 2, 3)
# What each VASP stage actually ran with, read after the run from the stage's
# own directory: the INCAR as Custodian left it (Custodian edits INCAR in place,
# so this is the input of the last VASP execution) and every correction
# Custodian recorded in custodian.json. A correction can change the method of a
# stage at run time (for example VaspErrorHandler's "tet" correction replaces
# the tetrahedron method by Gaussian smearing when a mesh has fewer than four
# k-points), so the result shows it instead of leaving it in a file on POWER.
STAGE_EXECUTION_SCHEMA = "bmd_compute.stage_execution"
STAGE_EXECUTION_SCHEMA_VERSION = 1
# Context key carrying the ordered stage directories (list of
# {"stage": 1-based index, "name": directory name, "directory": path,
# "stage_type": value}).
STAGE_DIRECTORIES_CONTEXT_KEY = "stage_directories"
EXECUTED_INCAR_KEYS = ("ENCUT", "KSPACING", "ISMEAR", "SIGMA")
CUSTODIAN_LOG_FILENAME = "custodian.json"
# Stages whose directory holds no single VASP run (Phonopy task sets).
_STAGE_TYPES_WITHOUT_SINGLE_RUN = ("phonon_forces",)
_STAGE_EXECUTION_MAX_CORRECTIONS = 50
# VASP prints the irreducible k-point count once, in OUTCAR's "Dimension of
# arrays" block, after the POTCAR headers; reading this much covers any
# number of species.
_OUTCAR_NKPTS = re.compile(rb"NKPTS\s*=\s*(\d+)")
_OUTCAR_NKPTS_READ_BYTES = 1 << 20


def parse_result_paths(
    paths: dict[str, str],
    context: dict,
    *,
    display_paths: dict[str, str] | None = None,
    parser_name: str = "pymatgen",
    include_remote_metadata: bool = False,
) -> dict:
    """
    Parse completed VASP result files from paths that already exist locally.

    This module is intentionally self-contained so the same source can be sent
    to PowerSLURM and executed beside the result files without importing the
    BMD web application package.
    """

    started = time.time()

    from pymatgen.core import Structure
    from pymatgen.io.vasp.outputs import Vasprun

    shown_paths = display_paths or paths
    files = {
        key: {
            "path": value,
        }
        for key, value in shown_paths.items()
        if value
    }
    available_file_keys = set(files)
    result_spec = _result_spec_from_context(context)
    parse_dos = _workflow_result_parse_dos(
        result_spec,
        available_file_keys=available_file_keys,
    )
    parse_eigenvalues = _workflow_result_parse_eigenvalues(
        result_spec,
        available_file_keys=available_file_keys,
    )

    contcar_structure = Structure.from_file(str(paths["contcar"]))

    try:
        vasprun = Vasprun(
            str(paths["vasprun"]),
            **_vasprun_parse_kwargs(
                parse_dos=parse_dos,
                parse_eigenvalues=parse_eigenvalues,
            ),
        )
    except TypeError:
        vasprun = Vasprun(
            str(paths["vasprun"]),
            **_vasprun_parse_kwargs(
                parse_dos=parse_dos,
                parse_eigenvalues=parse_eigenvalues,
                legacy_eigen_arg=True,
            ),
        )

    final_structure = getattr(vasprun, "final_structure", None) or contcar_structure
    final_energy = _float_or_none(getattr(vasprun, "final_energy", None))
    natoms = len(final_structure)
    energy_per_atom = (
        _round_float(final_energy / natoms)
        if final_energy is not None and natoms
        else None
    )
    electronic_convergence = getattr(vasprun, "converged_electronic", None)
    if electronic_convergence is None:
        electronic_convergence = getattr(vasprun, "converged", None)
    ionic_convergence = None
    if _result_has_final_relaxation_stage(result_spec):
        ionic_convergence = getattr(vasprun, "converged_ionic", None)

    workflow_payload = _render_workflow_results(
        result_spec,
        vasprun=vasprun,
        files=files,
        local_paths=paths,
    )
    final_formula = final_structure.composition.reduced_formula
    cif_text = final_structure.to(fmt="cif")

    outcar_evidence = outcar_termination_evidence(
        paths["outcar"],
        parameters=getattr(vasprun, "parameters", None),
    )
    diagnostics = {
        "outcar_parsed": outcar_evidence["readable"],
        "outcar_error": outcar_evidence["error"],
        "outcar_evidence": outcar_evidence,
        "parser": parser_name,
    }
    if include_remote_metadata:
        diagnostics["remote_parsing"] = {
            "source_file_bytes": _source_file_bytes(paths),
            "source_bytes": _source_bytes(paths),
            "remote_parse_elapsed_s": _round_float(time.time() - started),
        }

    result = {
        "status": "success",
        "title": "Results Summary",
        "completion_status": _completion_status(context),
        "final_energy_ev": _round_float(final_energy),
        "energy_per_atom_ev": energy_per_atom,
        "ionic_steps": len(getattr(vasprun, "ionic_steps", []) or []),
        "electronic_convergence": _bool_or_none(electronic_convergence),
        "converged_electronic": _bool_or_none(electronic_convergence),
        "ionic_convergence": _bool_or_none(ionic_convergence),
        "converged_ionic": _bool_or_none(ionic_convergence),
        "final_formula": final_formula,
        "natoms": natoms,
        "files": {key: value["path"] for key, value in files.items()},
        "diagnostics": diagnostics,
        "visualizations": workflow_payload["visualizations"],
        "viewer": {
            "format": "cif",
            "source": "CONTCAR",
            "cif": cif_text,
        },
    }
    result.update(workflow_payload["summaries"])
    relaxation = _geometry_relaxation_payload(
        result_spec,
        vasprun=vasprun,
        local_paths=paths,
        vasprun_class=Vasprun,
    )
    if relaxation is not None:
        result["geometry_relaxation"] = relaxation
    convergence = geometry_convergence_payload(paths.get(GEOMETRY_CONVERGENCE_RECORD_KEY))
    if convergence is not None:
        result["geometry_convergence"] = convergence
        apply_accepted_relaxation(relaxation, convergence)
    execution = stage_execution_payload(context.get(STAGE_DIRECTORIES_CONTEXT_KEY))
    if execution is not None:
        result["stage_execution"] = execution
    return result


def _read_optional_text(directory: str, filename: str) -> tuple[str | None, str | None]:
    """Text of ``filename`` or ``filename.gz`` in ``directory``, and the path read."""

    for candidate in (os.path.join(directory, filename), os.path.join(directory, filename + ".gz")):
        if not os.path.isfile(candidate):
            continue
        opener = gzip.open if candidate.endswith(".gz") else open
        with opener(candidate, "rb") as handle:
            return handle.read().decode("utf-8", errors="replace"), candidate
    return None, None


def _executed_incar(directory: str) -> dict:
    text, path = _read_optional_text(directory, "INCAR")
    if text is None:
        return {"status": "unavailable", "reason": "INCAR not found in the stage directory"}
    from pymatgen.io.vasp.inputs import Incar

    incar = Incar.from_str(text)
    values = {key: _json_scalar(incar.get(key)) for key in EXECUTED_INCAR_KEYS}
    payload = {"status": "available", "file": os.path.basename(path), "values": values}
    payload["irreducible_kpoints"] = _outcar_irreducible_kpoints(directory)
    kpoints_text, kpoints_path = _read_optional_text(directory, "KPOINTS")
    if values.get("KSPACING") is None and kpoints_text is not None:
        payload["kpoints"] = _kpoints_summary(kpoints_text)
    elif kpoints_text is not None:
        # VASP reads a KPOINTS file in preference to KSPACING.
        payload["kpoints"] = _kpoints_summary(kpoints_text)
        payload["kpoints"]["note"] = "a KPOINTS file is present, so VASP used it instead of KSPACING"
    return payload


def _outcar_irreducible_kpoints(directory: str) -> dict:
    """VASP's own count of irreducible k-points (``NKPTS``) from the stage's OUTCAR.

    This is the count VASP's tetrahedron check uses ("fewer than 4"). After a
    Custodian rerun, OUTCAR belongs to the last run, so the count is the one
    the final settings gave.
    """

    for name in ("OUTCAR", "OUTCAR.gz"):
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        try:
            with _open_outcar(path) as handle:
                head = handle.read(_OUTCAR_NKPTS_READ_BYTES)
        except Exception as exc:
            return {"status": "unreadable", "reason": _short_message(exc)}
        match = _OUTCAR_NKPTS.search(head)
        if match is None:
            return {"status": "unavailable", "reason": "OUTCAR records no NKPTS"}
        return {"status": "available", "nkpts_irreducible": int(match.group(1)), "file": name}
    return {"status": "unavailable", "reason": "OUTCAR not found in the stage directory"}


def _kpoints_summary(text: str) -> dict:
    try:
        from pymatgen.io.vasp.inputs import Kpoints

        kpoints = Kpoints.from_str(text)
    except Exception as exc:
        return {"status": "unreadable", "reason": _short_message(exc)}
    style = getattr(getattr(kpoints, "style", None), "name", str(getattr(kpoints, "style", "")))
    summary: dict[str, Any] = {"status": "available", "style": style}
    kpts = list(getattr(kpoints, "kpts", None) or [])
    if style.lower().startswith(("gamma", "monkhorst")) and len(kpts) == 1:
        summary["mesh"] = [int(value) for value in kpts[0]]
    else:
        summary["num_kpts"] = int(getattr(kpoints, "num_kpts", 0) or len(kpts))
    return summary


def _handler_name(handler: Any) -> str:
    if isinstance(handler, dict):
        return str(handler.get("@class") or handler.get("name") or "unknown handler")
    if handler is None:
        return "unknown handler"
    return str(handler)


def _custodian_corrections(directory: str) -> dict:
    text, path = _read_optional_text(directory, CUSTODIAN_LOG_FILENAME)
    if text is None:
        return {"status": "unavailable", "reason": "custodian.json not found in the stage directory"}
    import json

    try:
        log = json.loads(text)
    except ValueError as exc:
        return {"status": "unreadable", "reason": _short_message(exc)}
    if not isinstance(log, list):
        return {"status": "unreadable", "reason": "custodian.json is not a list of runs"}
    corrections = []
    for run_index, run in enumerate(log, start=1):
        for correction in (run or {}).get("corrections") or ():
            corrections.append(
                {
                    "run": run_index,
                    "handler": _handler_name(correction.get("handler")),
                    "errors": [str(error) for error in correction.get("errors") or ()],
                    "actions": _json_value(correction.get("actions") or []),
                }
            )
    payload = {
        "status": "available",
        "file": os.path.basename(path),
        "runs": len(log),
        "correction_count": len(corrections),
        "corrections": corrections[:_STAGE_EXECUTION_MAX_CORRECTIONS],
    }
    if len(corrections) > _STAGE_EXECUTION_MAX_CORRECTIONS:
        payload["truncated"] = True
    return payload


def stage_execution_record(entry: dict) -> dict:
    """What one stage ran with: executed INCAR values and Custodian's corrections."""

    record = {
        "stage": entry.get("stage"),
        "name": entry.get("name"),
        "stage_type": entry.get("stage_type"),
    }
    directory = entry.get("directory")
    if entry.get("stage_type") in _STAGE_TYPES_WITHOUT_SINGLE_RUN:
        record["status"] = "not_read"
        record["reason"] = "a phonon force stage holds one VASP run per displacement; they are not summarised here"
        return record
    if not directory or not os.path.isdir(directory):
        record["status"] = "unavailable"
        record["reason"] = "stage directory not found"
        return record
    record["status"] = "available"
    try:
        record["incar"] = _executed_incar(directory)
    except Exception as exc:
        record["incar"] = {"status": "unreadable", "reason": _short_message(exc)}
    try:
        record["custodian"] = _custodian_corrections(directory)
    except Exception as exc:
        record["custodian"] = {"status": "unreadable", "reason": _short_message(exc)}
    return record


def stage_execution_payload(entries: Any) -> dict | None:
    """The stage-execution record of a run, or None when no stage directories are known."""

    if not isinstance(entries, list) or not entries:
        return None
    stages = [stage_execution_record(dict(entry)) for entry in entries if isinstance(entry, dict)]
    corrected = [
        stage["stage"]
        for stage in stages
        if (stage.get("custodian") or {}).get("correction_count")
    ]
    return {
        "schema": STAGE_EXECUTION_SCHEMA,
        "schema_version": STAGE_EXECUTION_SCHEMA_VERSION,
        "stages": stages,
        "stages_with_corrections": corrected,
        "correction_count": sum(
            int((stage.get("custodian") or {}).get("correction_count") or 0) for stage in stages
        ),
    }


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value)


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return _json_scalar(value)


def _short_message(exc: Exception) -> str:
    return (str(exc) or type(exc).__name__).splitlines()[0][:300]


def _open_outcar(path: str):
    lowered = str(path).lower()
    if lowered.endswith(".gz"):
        return gzip.open(path, "rb")
    if lowered.endswith(".bz2"):
        return bz2.open(path, "rb")
    if lowered.endswith((".xz", ".lzma")):
        return lzma.open(path, "rb")
    return open(path, "rb")


def _outcar_events(path: str) -> tuple[list[bytes], bytes]:
    """VASP's own OUTCAR statements in file order, and the first bytes of the file.

    The whole file is read (in 1 MiB blocks, decompressed as needed) and
    searched for fixed byte strings; nothing is inferred from where the file ends.
    """

    overlap = max(len(marker) for marker in _OUTCAR_MARKERS) - 1
    events: list[tuple[int, bytes]] = []
    head = b""
    carry = b""
    offset = 0  # absolute file offset of ``carry``'s first byte
    with _open_outcar(path) as handle:
        while True:
            block = handle.read(_OUTCAR_READ_BYTES)
            if not block:
                break
            if len(head) < _OUTCAR_HEADER_BYTES:
                head += block[: _OUTCAR_HEADER_BYTES - len(head)]
            window = carry + block
            for marker in _OUTCAR_MARKERS:
                start = window.find(marker)
                while start >= 0:
                    # A match lying wholly inside ``carry`` was found in the previous window.
                    if start + len(marker) > len(carry):
                        events.append((offset + start, marker))
                    start = window.find(marker, start + 1)
            carry = window[-overlap:] if overlap else b""
            offset += len(window) - len(carry)
    events.sort(key=lambda event: event[0])
    return [marker for _offset, marker in events], head


def _ionic_relaxation(parameters) -> bool | None:
    """Whether the calculation is an ionic relaxation, from its own effective parameters."""

    try:
        nsw = int((parameters or {}).get("NSW"))
        ibrion = int((parameters or {}).get("IBRION"))
    except (AttributeError, TypeError, ValueError):
        return None
    return nsw > 0 and ibrion in RELAXATION_IBRION


def outcar_termination_evidence(path: str | None, *, parameters=None) -> dict:
    """Termination and convergence as reported by VASP itself in OUTCAR.

    These fields repeat VASP's own statements. They are not an independent
    validation of the calculation, and they never decide whether a calculation
    is accepted: they are reported beside, never instead of, the vasprun.xml
    convergence flags and the existing acceptance logic. ``parameters`` are the
    calculation's effective parameters (vasprun.xml); they decide only whether
    VASP's ionic-convergence statement applies (an ionic relaxation: NSW > 0
    and IBRION 1, 2 or 3).

    - ``normal_termination``: VASP wrote its end-of-run timing block (also after a soft stop).
    - ``ionic_steps``: ionic steps whose energy block VASP wrote.
    - ``electronic_converged_final_step``: VASP reported EDIFF reached in the last ionic step's SCF loop.
    - ``electronic_unconverged_steps``: ionic steps for which VASP did not report it.
    - ``ionic_relaxation`` / ``ionic_converged``: for a relaxation, whether VASP reported
      EDIFFG reached; ``None`` when not a relaxation or unknown.
    """

    relaxation = _ionic_relaxation(parameters)
    evidence = {
        "source": "OUTCAR",
        "reported_by": "VASP",
        "independent_validation": False,
        "used_for_acceptance": False,
        "readable": False,
        "error": "",
        "normal_termination": None,
        "ionic_steps": None,
        "electronic_converged_final_step": None,
        "electronic_unconverged_steps": None,
        "ionic_relaxation": relaxation,
        "ionic_converged": None,
    }
    if not path:
        evidence["error"] = "No OUTCAR was found."
        return evidence
    try:
        events, head = _outcar_events(str(path))
    except FileNotFoundError:
        evidence["error"] = "No OUTCAR was found."
        return evidence
    except Exception as exc:  # noqa: BLE001 - unreadable or corrupt (compressed) file
        evidence["error"] = f"OUTCAR could not be read: {type(exc).__name__}: {exc}"
        return evidence
    if not events and OUTCAR_HEADER not in head:
        evidence["error"] = "OUTCAR is empty." if not head else "The file is not a VASP OUTCAR."
        return evidence

    step_electronic: list[bool] = []
    ediff_reached = False
    for marker in events:
        if marker == OUTCAR_EDIFF_REACHED:
            ediff_reached = True
        elif marker == OUTCAR_IONIC_STEP:
            step_electronic.append(ediff_reached)
            ediff_reached = False
    evidence.update(
        readable=True,
        normal_termination=OUTCAR_NORMAL_TERMINATION in events,
        ionic_steps=len(step_electronic),
        electronic_converged_final_step=step_electronic[-1] if step_electronic else None,
        electronic_unconverged_steps=step_electronic.count(False),
        ionic_converged=(OUTCAR_IONIC_CONVERGED in events) if relaxation else None,
    )
    return evidence


def apply_accepted_relaxation(relaxation, convergence) -> None:
    """Label the stress diagnostic with the relaxation the controller accepted.

    An accepted refinement is not stage 2 of the workflow: its stage number is
    removed and the label names the refinement. Results without a convergence
    record (historical runs) are unchanged.
    """

    if not isinstance(relaxation, dict) or not isinstance(convergence, dict) or not convergence.get("accepted_stage"):
        return
    relaxation["accepted_stage"] = convergence["accepted_stage"]
    relaxation["stage_label"] = convergence["accepted_stage_label"]
    if convergence["accepted_stage"] == "refinement":
        relaxation["stage_index"] = None


def geometry_convergence_payload(path) -> dict | None:
    """Summary of the adaptive geometry-convergence record at ``path`` (self-contained)."""

    if not path:
        return None
    import json

    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
    except Exception as exc:  # noqa: BLE001 - the record is optional evidence
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
    return geometry_convergence_summary(record)


# Display categories of the adaptive geometry-convergence outcome.
GEOMETRY_CONVERGENCE_CATEGORIES = {
    "accepted": "accepted",
    "unresolved": "scientific_non_acceptance",
    "invalid_evidence": "missing_or_invalid_evidence",
    "execution_failure": "execution_failure",
    "resource_budget_exhausted": "resource_exhaustion",
    "interrupted": "interrupted_or_abandoned",
}
_SUMMARY_TEXT_MAX = 500
_SUMMARY_LIST_MAX = 20


def geometry_convergence_summary(record) -> dict:
    """The bounded, display-safe part of a geometry-convergence record.

    Mirrors ``backend.calculations.geometry_convergence``. Only whitelisted
    fields, numbers and bounded text are returned (never file-system paths
    or raw content). A record still ``in_progress`` belongs to a run that
    stopped without an observed failure in its pending operation:
    interrupted or abandoned. An observed failure of a VASP operation is
    recorded by the runner as an execution failure.
    """

    if not isinstance(record, dict) or record.get("schema") != GEOMETRY_CONVERGENCE_RECORD_SCHEMA:
        return {"status": "unavailable", "reason": "not a geometry-convergence record"}
    version = record.get("schema_version")
    if type(version) is not int or version != GEOMETRY_CONVERGENCE_RECORD_SCHEMA_VERSION:
        return {"status": "unavailable", "reason": "unsupported geometry-convergence record version"}

    def number(value):
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None

    def text(value):
        return str(value)[:_SUMMARY_TEXT_MAX] if isinstance(value, (str, int, float)) and not isinstance(value, bool) else None

    def texts(values):
        return [text(v) for v in (values if isinstance(values, list) else [])[:_SUMMARY_LIST_MAX] if text(v) is not None]

    status = record.get("status")
    if status not in GEOMETRY_CONVERGENCE_CATEGORIES and status != "in_progress":
        return {"status": "unavailable", "reason": "unknown geometry-convergence status"}
    interrupted = status == "in_progress"
    status = "interrupted" if interrupted else status
    pending = record.get("pending_stage") if isinstance(record.get("pending_stage"), dict) else {}
    pending_operation = text(pending.get("operation")) if interrupted else None
    reasons = texts(record.get("reasons"))
    if interrupted:
        reasons.append(
            f"the run stopped during {pending_operation or 'an operation'} without an observed failure (interrupted or abandoned)"
        )
    failed_operation = next(
        (
            text(entry.get("operation"))
            for entry in reversed(record.get("operations") if isinstance(record.get("operations"), list) else [])
            if isinstance(entry, dict) and entry.get("state") == "failed"
        ),
        None,
    )

    attempts = []
    for attempt in (record.get("attempts") if isinstance(record.get("attempts"), list) else [])[:_SUMMARY_LIST_MAX]:
        if not isinstance(attempt, dict):
            continue
        probe = attempt.get("probe") if isinstance(attempt.get("probe"), dict) else {}
        checks = attempt.get("checks") if isinstance(attempt.get("checks"), list) else []
        magnetic = next((c for c in checks if isinstance(c, dict) and c.get("name") == "probe_magnetisation"), None)
        verified = (magnetic or {}).get("magnetic_state_verified")
        mesh = attempt.get("probe_kpoints") if isinstance(attempt.get("probe_kpoints"), dict) else {}
        attempts.append(
            {
                "role": text(attempt.get("role")),
                "relaxation_stage": text(attempt.get("relaxation_stage")),
                "relaxation_encut": number(attempt.get("relaxation_encut")),
                "probe_encut": number(attempt.get("probe_encut")),
                "probe_max_force_ev_a": number(probe.get("max_force_ev_a")),
                "probe_pressure_kbar": number(probe.get("pressure_kbar")),
                "probe_max_stress_kbar": number(probe.get("max_stress_kbar")),
                "magnetic_state_verified": verified if isinstance(verified, bool) else None,
                "kpoints_sha256": text(mesh.get("sha256")),
                "category": text(attempt.get("category")),
                "decision": text(attempt.get("decision")),
                "reasons": texts(attempt.get("reasons")),
            }
        )
    policy = record.get("policy") if isinstance(record.get("policy"), dict) else {}
    acceptance = policy.get("acceptance") if isinstance(policy.get("acceptance"), dict) else {}
    downstream = []
    for item in (record.get("downstream_cutoffs") if isinstance(record.get("downstream_cutoffs"), list) else [])[:_SUMMARY_LIST_MAX]:
        if isinstance(item, dict):
            downstream.append({"stage_type": text(item.get("stage_type")), "theory": text(item.get("theory")), "encut": number(item.get("encut"))})
    frozen = record.get("frozen_kpoints") if isinstance(record.get("frozen_kpoints"), dict) else {}
    accepted_stage = record.get("accepted_stage") if status == "accepted" and record.get("accepted_stage") in ("initial", "refinement") else None
    return {
        "status": status,
        "category": GEOMETRY_CONVERGENCE_CATEGORIES[status],
        "outcome": text(record.get("outcome")) or ("interrupted" if interrupted else None),
        "reasons": reasons,
        "failed_operation": failed_operation,
        "policy": {
            **{key: number(policy.get(key)) for key in ("initial_encut", "refinement_encut", "probe_encut", "max_refinements")},
            "acceptance": {
                key: number(acceptance.get(key))
                for key in ("max_force_ev_a", "max_abs_pressure_kbar", "max_abs_stress_component_kbar", "max_magnetisation_change_mub")
            },
        },
        "accepted_encut": number(record.get("accepted_encut")),
        "accepted_stage": accepted_stage,
        "accepted_stage_label": (
            "refinement relaxation (adaptive geometry convergence)"
            if accepted_stage == "refinement"
            else "stage 2 (final pass of the canonical relaxation)"
            if accepted_stage == "initial"
            else None
        ),
        "refinements": number(record.get("refinements")),
        "downstream_cutoffs": downstream,
        "frozen_kpoints_sha256": text(frozen.get("sha256")),
        "pending_operation": pending_operation,
        "attempts": attempts,
    }

def remote_failure_result(paths: dict[str, str], exc: Exception) -> dict:
    return {
        "status": "failed",
        "title": "Results Summary Failed",
        "stage": "Results Parsing",
        "reason": str(exc).strip() or "Remote pymatgen result parsing failed.",
        "suggestion": "Check that the remote VASP output files are complete and readable.",
        "files": dict(paths),
        "exception_text": str(exc),
        "traceback": "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        ),
        "diagnostics": {
            "parser": "pymatgen-remote",
            "remote_parsing": {
                "source_file_bytes": _source_file_bytes(paths),
                "source_bytes": _source_bytes(paths),
            },
        },
    }


def _result_spec_from_context(context: dict | None) -> dict | None:
    if not context:
        return None
    return context.get("workflow_spec") or context.get("calculation_spec")


def _workflow_stage_types(spec: dict | None) -> tuple[str, ...]:
    if not isinstance(spec, dict):
        return ()

    stages = spec.get("stages")
    if isinstance(stages, list):
        return tuple(
            str(stage.get("stage_type") or "").strip().lower()
            for stage in stages
            if isinstance(stage, dict)
        )

    purpose = str(spec.get("purpose") or "").strip().lower()
    if purpose == "double_relax":
        return ("relax", "relax")
    if purpose == "relax_static":
        return ("relax", "static")
    if purpose == "dos":
        return ("relax", "static", "dos")
    if purpose == "band_structure":
        return ("relax", "static", "band_structure")
    return (purpose,) if purpose else ()


def _workflow_result_parse_dos(
    spec: dict | None,
    *,
    available_file_keys: set[str] | None = None,
) -> bool:
    stage_types = _workflow_stage_types(spec)
    return "dos" in stage_types or bool(
        available_file_keys and "doscar" in available_file_keys
    )


def _workflow_result_parse_eigenvalues(
    spec: dict | None,
    *,
    available_file_keys: set[str] | None = None,
) -> bool:
    stage_types = _workflow_stage_types(spec)
    return "band_structure" in stage_types or bool(
        available_file_keys and "kpoints" in available_file_keys
    )


def _render_workflow_results(
    spec: dict | None,
    *,
    vasprun,
    files: dict,
    local_paths: dict,
) -> dict:
    summaries = {}
    visualizations = []
    stage_types = _workflow_stage_types(spec)
    available_file_keys = set(files)

    if "dos" in stage_types or "doscar" in available_file_keys:
        summary, visualization = _dos_result_payload(vasprun, files)
        summaries["dos"] = summary
        if visualization is not None:
            visualizations.append(visualization)

    if "phonon_forces" in stage_types or PHONON_BAND_STRUCTURE_KEY in available_file_keys:
        summary, phonon_visualizations = _phonon_result_payload(local_paths)
        summaries["phonons"] = summary
        visualizations.extend(phonon_visualizations)

    if "band_structure" in stage_types or "kpoints" in available_file_keys:
        summary, visualization = _band_structure_result_payload(
            vasprun,
            files,
            local_paths,
        )
        summaries["band_structure"] = summary
        if visualization is not None:
            visualizations.append(visualization)

    return {
        "summaries": summaries,
        "visualizations": visualizations,
    }


def _dos_result_payload(vasprun, files: dict) -> tuple[dict, dict | None]:
    total_dos = _total_dos_from_vasprun(vasprun)
    energies = _as_float_list(getattr(total_dos, "energies", None))
    densities = getattr(total_dos, "densities", None) or {}
    efermi = _float_or_none(
        getattr(total_dos, "efermi", None)
        if total_dos is not None
        else None
    )
    if efermi is None:
        efermi = _float_or_none(getattr(vasprun, "efermi", None))

    summary = {
        "available": total_dos is not None,
        "source": "vasprun.xml",
        "doscar": files.get("doscar", {}).get("path"),
        "energy_points": len(energies) if energies else None,
        "energy_min_ev": _round_float(min(energies)) if energies else None,
        "energy_max_ev": _round_float(max(energies)) if energies else None,
        "spin_channels": len(densities) if densities else None,
        "fermi_level_ev": _round_float(efermi),
    }
    if total_dos is None or not energies or not densities:
        return summary, None

    x_values = [
        _round_float(energy - efermi) if efermi is not None else _round_float(energy)
        for energy in energies
    ]
    traces = []
    for spin, values in densities.items():
        y_values = _as_float_list(values)
        if not y_values:
            continue
        multiplier = -1.0 if _is_spin_down(spin) else 1.0
        traces.append(
            {
                "name": _spin_label(spin),
                "y": [_round_float(multiplier * value) for value in y_values],
            }
        )

    if not traces:
        return summary, None

    visualization = {
        "id": "dos",
        "element_id": "workflow-visualization-dos",
        "kind": "line_plot",
        "title": "Density of States",
        "subtitle": "Total DOS from vasprun.xml",
        "download_filename": "density_of_states.png",
        "plot": {
            "x": x_values,
            "traces": traces,
            "xaxis_title": "Energy - E_F (eV)" if efermi is not None else "Energy (eV)",
            "yaxis_title": "Density of States",
            "x_hover_unit": " eV",
            "y_hover_unit": "",
            "energy_reference": "fermi" if efermi is not None else "absolute",
            "reference_axis": "x" if efermi is not None else None,
            "fermi_level_ev": _round_float(efermi),
            "source": "vasprun.xml",
        },
    }
    return summary, visualization


def _band_structure_result_payload(
    vasprun,
    files: dict,
    local_paths: dict,
) -> tuple[dict, dict | None]:
    band_structure, fermi_reference = band_structure_with_fermi_reference(vasprun, local_paths)
    bands = getattr(band_structure, "bands", None) or {}
    kpoint_count = _band_kpoint_count(band_structure, bands)
    band_count = _band_count(bands)
    efermi = _float_or_none(getattr(band_structure, "efermi", None))
    gap = _band_gap_summary(band_structure)

    summary = {
        "available": band_structure is not None and bool(bands),
        "source": "vasprun.xml",
        "kpoints": files.get("kpoints", {}).get("path"),
        "bands": band_count,
        "kpoints_count": kpoint_count,
        "spin_channels": len(bands) if bands else None,
        "fermi_level_ev": _round_float(efermi),
        "band_gap_ev": gap["band_gap_ev"],
        "is_metal": gap["is_metal"],
        "direct_gap": gap["direct_gap"],
        # Path-only runs: the reference record withholds the Fermi-dependent properties.
        **(fermi_reference or {}),
    }
    if band_structure is None or not bands or not kpoint_count:
        return summary, None

    x_values = _band_distances(band_structure, kpoint_count)
    ticks = _band_ticks(band_structure, x_values)
    traces = []
    spin_polarized = len(bands) > 1
    for spin, matrix in bands.items():
        spin_label = _spin_label(spin) if spin_polarized else "Bands"
        spin_down = _is_spin_down(spin)
        rows = _matrix_rows(matrix)
        for band_index, row in enumerate(rows, start=1):
            if len(row) != len(x_values):
                continue
            if efermi is not None:
                y_values = [_round_float(value - efermi) for value in row]
            else:
                y_values = [_round_float(value) for value in row]
            traces.append(
                {
                    "name": spin_label,
                    "legendgroup": spin_label,
                    "showlegend": spin_polarized and band_index == 1,
                    "color": "#c94001" if spin_down else "#1a6aff",
                    "dash": "dash" if spin_down else "solid",
                    "y": y_values,
                }
            )

    if not traces:
        return summary, None

    visualization = {
        "id": "band_structure",
        "element_id": "workflow-visualization-band-structure",
        "kind": "line_plot",
        "title": "Band Structure",
        "subtitle": "Line-mode band path from vasprun.xml",
        "download_filename": "band_structure.png",
        "plot": {
            "x": x_values,
            "traces": traces,
            "xaxis_title": "K-point path",
            "yaxis_title": "Energy - E_F (eV)" if efermi is not None else "Energy (eV)",
            "yaxis_range": BAND_STRUCTURE_INITIAL_YAXIS_RANGE,
            "x_hover_unit": "",
            "y_hover_unit": " eV",
            "tickvals": ticks["tickvals"],
            "ticktext": ticks["ticktext"],
            "vertical_lines": ticks["tickvals"],
            "energy_reference": "fermi" if efermi is not None else "absolute",
            "reference_axis": "y" if efermi is not None else None,
            "fermi_level_ev": _round_float(efermi),
            "source": "vasprun.xml",
        },
    }
    return summary, visualization


# --------------------------------------------------------------------- phonons
#
# atomate2's phonon analysis job (generate_frequencies_eigenvectors) writes the
# Phonopy outputs presented here:
#   phonon_band_structure.yaml - Phonopy band.yaml format (q-points, distances,
#                                signed frequencies in THz, segment lengths);
#   phonon_dos.yaml            - Phonopy total DOS text (frequency in THz,
#                                DOS in states/THz per primitive cell; despite
#                                the .yaml name it is two-column text);
#   phonopy.yaml               - Phonopy settings (symmetry tolerance).
# The spectrum is read, never recomputed. Phonopy does not write path labels
# into band.yaml, so high-symmetry labels are recovered by matching segment end
# points against the same pymatgen KPathSeek path atomate2 used to build the
# q-point path; unmatched points keep an unlabeled separator.

PHONON_BAND_STRUCTURE_KEY = "phonon_band_structure"
PHONON_DOS_KEY = "phonon_dos"
PHONOPY_YAML_KEY = "phonopy_yaml"
PHONON_FILE_KEYS = (PHONON_BAND_STRUCTURE_KEY, PHONON_DOS_KEY, PHONOPY_YAML_KEY)
# Reporting threshold for negative frequencies. It separates values that are
# commonly numerical (acoustic-sum-rule) deviations from larger imaginary
# modes for presentation only; it is not a dynamical-stability verdict.
PHONON_IMAGINARY_REPORT_THRESHOLD_THZ = 0.1
PHONON_QPOINT_MATCH_TOL = 1e-4
PHONON_TRACE_COLOR = "#1a6aff"


def _load_yaml_file(path: str):
    try:
        import yaml

        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        with open(path, encoding="utf-8") as handle:
            return yaml.load(handle, Loader=loader)
    except ImportError:
        from ruamel.yaml import YAML

        with open(path, encoding="utf-8") as handle:
            return YAML(typ="safe").load(handle)


def _phonopy_header(path: str | None) -> dict:
    """Phonopy version and symmetry tolerance from the top of phonopy.yaml.

    Unavailable metadata is reported in ``problem`` and left as None; no
    assumed value is substituted.
    """

    header = {"version": None, "symmetry_tolerance": None, "problem": None}
    if not path or not os.path.exists(path):
        header["problem"] = "phonopy.yaml was not found"
        return header
    try:
        with open(path, encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if index > 60:
                    break
                text = line.strip()
                if text.startswith("version:"):
                    header["version"] = text.split(":", 1)[1].strip().strip('"')
                elif text.startswith("symmetry_tolerance:"):
                    header["symmetry_tolerance"] = _float_or_none(text.split(":", 1)[1].strip())
    except (OSError, UnicodeDecodeError) as exc:
        header.update(version=None, symmetry_tolerance=None)
        header["problem"] = f"phonopy.yaml could not be read: {type(exc).__name__}"
        return header
    tolerance = header["symmetry_tolerance"]
    if tolerance is None or not math.isfinite(tolerance) or tolerance <= 0:
        header["symmetry_tolerance"] = None
        header["problem"] = "phonopy.yaml has no valid symmetry_tolerance"
    return header


def _require_finite(values, description: str) -> None:
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{description} contains non-finite values (NaN or Infinity).")


def _phonon_path_labels(band_data: dict, symprec: float | None) -> dict:
    """{label: fractional q} from the KPathSeek path atomate2 used."""

    if symprec is None:
        # Without Phonopy's recorded tolerance the path cannot be reproduced
        # faithfully; separators are kept unlabeled.
        return {}
    try:
        from pymatgen.core import Structure
        from pymatgen.symmetry.kpath import KPathSeek

        points = band_data.get("points") or []
        structure = Structure(
            band_data["lattice"],
            [point["symbol"] for point in points],
            [point["coordinates"] for point in points],
        )
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpath = KPathSeek(structure, symprec=symprec)._kpath  # noqa: SLF001
        return {
            str(label): [float(value) for value in coords]
            for label, coords in kpath["kpoints"].items()
        }
    except Exception:
        return {}


def _label_for_qpoint(qpoint, labels: dict) -> str:
    for label, coords in labels.items():
        if all(abs(float(a) - float(b)) < PHONON_QPOINT_MATCH_TOL for a, b in zip(qpoint, coords)):
            return _format_single_kpoint_label(label)
    return ""


def _same_qpoint(first, second) -> bool:
    return all(abs(float(a) - float(b)) < PHONON_QPOINT_MATCH_TOL for a, b in zip(first, second))


def _phonon_band_structure_payload(path: str, symprec: float | None) -> tuple[dict, dict | None]:
    data = _load_yaml_file(path) or {}
    qpoints = data.get("phonon") or []
    frequencies = [
        [float(mode["frequency"]) for mode in (qpoint.get("band") or [])]
        for qpoint in qpoints
    ]
    branch_count = len(frequencies[0]) if frequencies else 0
    if not qpoints or not branch_count or any(len(row) != branch_count for row in frequencies):
        raise ValueError("phonon_band_structure.yaml has no complete set of phonon frequencies.")
    distances = [float(qpoint["distance"]) for qpoint in qpoints]
    positions = [[float(value) for value in qpoint["q-position"]] for qpoint in qpoints]
    _require_finite([value for row in frequencies for value in row], "phonon_band_structure.yaml frequencies")
    _require_finite(distances, "phonon_band_structure.yaml distances")
    _require_finite([value for row in positions for value in row], "phonon_band_structure.yaml q-positions")

    segment_sizes = [int(value) for value in (data.get("segment_nqpoint") or [len(qpoints)])]
    if sum(segment_sizes) != len(qpoints):
        raise ValueError("phonon_band_structure.yaml segment lengths do not match its q-points.")
    segments = []
    start = 0
    for size in segment_sizes:
        segments.append((start, start + size - 1))
        start += size

    labels = _phonon_path_labels(data, symprec)

    # Plot coordinates: Phonopy distances as written. A gap (null) separates
    # segments whose end and start q-points differ (a path discontinuity),
    # so no line is drawn across the jump.
    x_values: list[float | None] = []
    gap_after: set[int] = set()
    for index, (first, last) in enumerate(segments):
        x_values.extend(distances[first:last + 1])
        if index + 1 < len(segments):
            next_first = segments[index + 1][0]
            if not _same_qpoint(positions[last], positions[next_first]):
                gap_after.add(index)
                x_values.append(None)

    traces = []
    for branch in range(branch_count):
        y_values: list[float | None] = []
        for index, (first, last) in enumerate(segments):
            y_values.extend(_round_float(frequencies[q][branch]) for q in range(first, last + 1))
            if index in gap_after:
                y_values.append(None)
        traces.append(
            {
                "name": "Phonons",
                "legendgroup": "Phonons",
                "showlegend": False,
                "color": PHONON_TRACE_COLOR,
                "dash": "solid",
                "y": y_values,
            }
        )

    tickvals: list[float] = []
    ticktext: list[str] = []
    path_labels: list[str] = []
    for index, (first, last) in enumerate(segments):
        start_label = _label_for_qpoint(positions[first], labels)
        end_label = _label_for_qpoint(positions[last], labels)
        start_x = _round_float(distances[first])
        if index == 0:
            tickvals.append(start_x)
            ticktext.append(start_label)
        elif (index - 1) in gap_after:
            # Discontinuity: label both ends, e.g. "U|K".
            if abs(tickvals[-1] - start_x) < 1e-8:
                ticktext[-1] = f"{ticktext[-1]}|{start_label}"
            else:
                tickvals.append(start_x)
                ticktext.append(start_label)
        tickvals.append(_round_float(distances[last]))
        ticktext.append(end_label)
        path_labels.append(f"{start_label or '?'}-{end_label or '?'}")

    all_frequencies = [value for row in frequencies for value in row]
    gamma_indices = [
        index for index, position in enumerate(positions) if _same_qpoint(position, (0.0, 0.0, 0.0))
    ]
    gamma_frequencies = (
        [_round_float(value) for value in sorted(frequencies[gamma_indices[0]])]
        if gamma_indices
        else None
    )
    negative = [value for value in all_frequencies if value < 0]
    threshold = PHONON_IMAGINARY_REPORT_THRESHOLD_THZ
    significant_points = []
    for index, row in enumerate(frequencies):
        lowest = min(row)
        if lowest < -threshold:
            significant_points.append(
                {
                    "q_position": positions[index],
                    "label": _label_for_qpoint(positions[index], labels) or None,
                    "distance": _round_float(distances[index]),
                    "lowest_frequency_thz": _round_float(lowest),
                    "modes_below_threshold": sum(1 for value in row if value < -threshold),
                }
            )
    if significant_points:
        imaginary_status = "significant"
        imaginary_note = (
            f"Frequencies below -{threshold} THz occur at {len(significant_points)} of "
            f"{len(qpoints)} path q-points (lowest {_round_float(min(all_frequencies))} THz). "
            "These may indicate a dynamical instability, or insufficient supercell size "
            "or convergence; they are reported, not corrected."
        )
    elif negative:
        imaginary_status = "small"
        imaginary_note = (
            f"Small negative frequencies (lowest {_round_float(min(negative))} THz, all above "
            f"-{threshold} THz) are present. Values this close to zero, typically on acoustic "
            "branches near Γ, are commonly numerical deviations."
        )
    else:
        imaginary_status = "none"
        imaginary_note = "No negative frequencies on the band path."

    summary = {
        "available": True,
        "source": os.path.basename(path),
        "qpoints": len(qpoints),
        "branches": branch_count,
        "segments": len(segments),
        "path_labels": path_labels,
        "discontinuities": len(gap_after),
        "labels_resolved": all(ticktext),
        "gamma_frequencies_thz": gamma_frequencies,
        "min_frequency_thz": _round_float(min(all_frequencies)),
        "max_frequency_thz": _round_float(max(all_frequencies)),
        "negative_frequency_values": len(negative),
        "imaginary_report_threshold_thz": threshold,
        "imaginary_status": imaginary_status,
        "imaginary_note": imaginary_note,
        "significant_imaginary_qpoints": significant_points[:20],
    }
    visualization = {
        "id": "phonon_band_structure",
        "element_id": "workflow-visualization-phonon-band-structure",
        "kind": "line_plot",
        "title": "Phonon Dispersion",
        "subtitle": (
            "Phonopy band path from phonon_band_structure.yaml; signed frequencies "
            "(negative values are imaginary modes), no interpolation or smoothing"
        ),
        "download_filename": "phonon_dispersion.png",
        "plot": {
            "x": [_round_float(value) if value is not None else None for value in x_values],
            "traces": traces,
            "xaxis_title": "Wave-vector path",
            "yaxis_title": "Frequency (THz)",
            "x_hover_unit": "",
            "y_hover_unit": " THz",
            "tickvals": tickvals,
            "ticktext": ticktext,
            "vertical_lines": tickvals,
            "energy_reference": "zero",
            "reference_axis": "y",
            "source": os.path.basename(path),
        },
    }
    return summary, visualization


def _phonon_dos_payload(path: str) -> tuple[dict, dict | None]:
    method = None
    frequencies: list[float] = []
    densities: list[float] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            if text.startswith("#"):
                method = method or text.lstrip("#").strip()
                continue
            columns = text.split()
            if len(columns) < 2:
                raise ValueError("phonon_dos.yaml has a malformed DOS row.")
            frequencies.append(float(columns[0]))
            densities.append(float(columns[1]))
    if len(frequencies) < 2:
        raise ValueError("phonon_dos.yaml contains no phonon DOS data.")
    _require_finite(frequencies, "phonon_dos.yaml frequencies")
    _require_finite(densities, "phonon_dos.yaml DOS values")
    integral = sum(
        0.5 * (densities[index] + densities[index + 1]) * (frequencies[index + 1] - frequencies[index])
        for index in range(len(frequencies) - 1)
    )
    summary = {
        "available": True,
        "source": os.path.basename(path),
        "method": method,
        "points": len(frequencies),
        "frequency_min_thz": _round_float(min(frequencies)),
        "frequency_max_thz": _round_float(max(frequencies)),
        "units": "states/THz per primitive cell",
        "integrated_modes": _round_float(integral, 3),
    }
    visualization = {
        "id": "phonon_dos",
        "element_id": "workflow-visualization-phonon-dos",
        "kind": "line_plot",
        "title": "Phonon Density of States",
        "subtitle": (
            "Total phonon DOS from phonon_dos.yaml"
            + (f" ({method})" if method else "")
            + "; normalised by Phonopy to 3N modes per primitive cell"
        ),
        "download_filename": "phonon_density_of_states.png",
        "plot": {
            "x": [_round_float(value) for value in frequencies],
            "traces": [{"name": "Total", "y": [_round_float(value) for value in densities]}],
            "xaxis_title": "Frequency (THz)",
            "yaxis_title": "DOS (states/THz per primitive cell)",
            "x_hover_unit": " THz",
            "y_hover_unit": "",
            "energy_reference": "zero",
            "reference_axis": "x",
            "source": os.path.basename(path),
        },
    }
    return summary, visualization


def _phonon_result_payload(local_paths: dict) -> tuple[dict, list[dict]]:
    """Phonon summary and plots; missing or unreadable files are reported, not fatal."""

    header = _phonopy_header(local_paths.get(PHONOPY_YAML_KEY))
    symprec = header["symmetry_tolerance"]
    summary: dict = {
        "available": False,
        "phonopy_version": header["version"],
        "symmetry_tolerance": header["symmetry_tolerance"],
        "band_structure": {"available": False},
        "dos": {"available": False},
        "problems": [],
    }
    if header["problem"]:
        summary["problems"].append(
            f"{header['problem']}; Phonopy version and symmetry tolerance are unavailable "
            "and high-symmetry labels were not reconstructed."
        )
    visualizations = []
    for key, builder, target in (
        (PHONON_BAND_STRUCTURE_KEY, lambda p: _phonon_band_structure_payload(p, symprec), "band_structure"),
        (PHONON_DOS_KEY, _phonon_dos_payload, "dos"),
    ):
        path = local_paths.get(key)
        if not path or not os.path.exists(path):
            summary["problems"].append(f"{key.replace('_', ' ')} output was not found.")
            continue
        try:
            part, visualization = builder(path)
        except Exception as exc:
            summary["problems"].append(f"{os.path.basename(path)} could not be read: {exc}")
            continue
        summary[target] = part
        if visualization is not None:
            visualizations.append(visualization)
    summary["available"] = bool(visualizations)
    return summary, visualizations


def _total_dos_from_vasprun(vasprun):
    complete_dos = getattr(vasprun, "complete_dos", None)
    return getattr(vasprun, "tdos", None) or getattr(complete_dos, "tdos", None)


def _band_structure_from_vasprun(vasprun, local_paths: dict, efermi: float | None = None):
    existing = getattr(vasprun, "band_structure", None)
    if existing is not None:
        return existing

    get_band_structure = getattr(vasprun, "get_band_structure", None)
    if not callable(get_band_structure):
        return None

    reference = {} if efermi is None else {"efermi": efermi}
    kpoints_path = local_paths.get("kpoints")
    if kpoints_path is not None:
        return get_band_structure(
            kpoints_filename=str(kpoints_path),
            line_mode=True,
            **reference,
        )

    return get_band_structure(line_mode=True, **reference)


# A non-self-consistent (ICHARG = 11) band structure along a k-point path cannot
# determine the Fermi energy (VASP Wiki: band-structure calculation using DFT),
# so its results use the preceding self-consistent static's Fermi energy as the
# reference. VASP's own value is kept separately; raw files are not changed.
PRECEDING_STATIC_OUTCAR_KEY = "preceding_static_outcar"
PATH_ONLY_BAND_GAP_REASON = (
    "Not reported for a non-self-consistent band path: band filling is not "
    "established along the path, so the gap and metallicity would depend on the "
    "Fermi reference."
)


def band_structure_with_fermi_reference(vasprun, local_paths: dict):
    """The band structure and, for a non-self-consistent run, its Fermi reference.

    The preceding self-consistent static's Fermi energy is authoritative
    whenever it is a finite number; the path run's own (unreliable) value is
    used only when the static value is missing, unreadable or invalid, and the
    reason is recorded. Self-consistent runs (HSE06) are returned exactly as
    before, with no record.

    A path-only run does not establish band filling, so pymatgen's band gap and
    metallicity (which depend on the chosen Fermi energy) are withheld as
    unavailable, with the reason, rather than reported. Eigenvalues and the
    aligned plot are unaffected.
    """

    run_band_structure = _band_structure_from_vasprun(vasprun, local_paths)
    incar = getattr(vasprun, "incar", None) or {}
    try:
        non_self_consistent = int(incar.get("ICHARG") or 0) == 11
    except (TypeError, ValueError):
        non_self_consistent = False
    if run_band_structure is None or not non_self_consistent:
        return run_band_structure, None

    record = {
        "fermi_level_source": "band_structure_run",
        "band_structure_run_fermi_level_ev": _round_float(_float_or_none(getattr(vasprun, "efermi", None))),
        "preceding_static_fermi_level_ev": None,
        "fermi_level_fallback_reason": None,
        "band_gap_ev": None,
        "is_metal": None,
        "direct_gap": None,
        "band_gap_unavailable_reason": PATH_ONLY_BAND_GAP_REASON,
    }
    static_outcar = local_paths.get(PRECEDING_STATIC_OUTCAR_KEY)
    static_efermi = None
    if not static_outcar:
        record["fermi_level_fallback_reason"] = "preceding static OUTCAR not available"
    else:
        try:
            from pymatgen.io.vasp.outputs import Outcar

            static_efermi = _float_or_none(Outcar(str(static_outcar)).efermi)
        except Exception as exc:  # noqa: BLE001 - unreadable evidence keeps the run's value
            record["fermi_level_fallback_reason"] = f"preceding static OUTCAR could not be read ({type(exc).__name__})"
        else:
            if static_efermi is None:
                record["fermi_level_fallback_reason"] = "preceding static OUTCAR records no Fermi energy"
            elif not math.isfinite(static_efermi):
                record["fermi_level_fallback_reason"] = "preceding static Fermi energy is not a finite number"
                static_efermi = None
    if static_efermi is None:
        return run_band_structure, record

    record["preceding_static_fermi_level_ev"] = _round_float(static_efermi)
    record["fermi_level_source"] = "preceding_static"
    return _band_structure_from_vasprun(vasprun, local_paths, efermi=static_efermi), record


def _geometry_relaxation_payload(result_spec, *, vasprun, local_paths: dict, vasprun_class) -> dict | None:
    """Cell-convergence diagnostic of the final Geometry Optimisation stage.

    VASP's own ionic convergence (the EDIFFG force criterion) is reported as
    VASP and pymatgen record it. The residual stress, volume and lattice
    changes of that stage are an independent diagnostic: they are recorded and
    classified against indicative reference levels, but never fail a run.
    """

    stage_types = _workflow_stage_types(result_spec)
    if "relax" not in stage_types or not _final_relaxation_has_cutoff_record(result_spec):
        return None
    source = None
    if local_paths.get(GEOMETRY_RELAXATION_VASPRUN_KEY):
        try:
            source = vasprun_class(
                str(local_paths[GEOMETRY_RELAXATION_VASPRUN_KEY]),
                parse_dos=False,
                parse_eigen=False,
                parse_projected_eigen=False,
                parse_potcar_file=False,
                exception_on_bad_xml=False,
            )
        except Exception as exc:  # noqa: BLE001 - the diagnostic is optional
            return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
    elif _result_has_final_relaxation_stage(result_spec):
        source = vasprun
    if source is None:
        return {"status": "unavailable", "reason": "final Geometry Optimisation output not available"}
    try:
        return geometry_relaxation_diagnostic(source, stage_index=_last_relax_stage_number(result_spec))
    except Exception as exc:  # noqa: BLE001 - a diagnostic never fails the result
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}


def _final_relaxation_has_cutoff_record(result_spec) -> bool:
    # Only calculations planned with the BMD Standard Geometry Relaxation
    # (plane-wave cutoff record) carry the diagnostic; older runs are unchanged.
    stages = (result_spec or {}).get("stages") if isinstance(result_spec, dict) else None
    relax = [
        stage
        for stage in stages or ()
        if isinstance(stage, dict) and str(stage.get("stage_type") or "").lower() == "relax"
    ]
    return bool(relax) and isinstance((relax[-1].get("options") or {}).get("plane_wave_cutoff"), dict)


def _last_relax_stage_number(result_spec) -> int | None:
    stage_types = _workflow_stage_types(result_spec)
    numbers = [index + 1 for index, stage_type in enumerate(stage_types) if stage_type == "relax"]
    return numbers[-1] if numbers else None


def _lattice_parameters(structure) -> dict:
    lattice = structure.lattice
    return {
        "a": _round_float(lattice.a),
        "b": _round_float(lattice.b),
        "c": _round_float(lattice.c),
        "alpha": _round_float(lattice.alpha),
        "beta": _round_float(lattice.beta),
        "gamma": _round_float(lattice.gamma),
        "volume": _round_float(lattice.volume),
    }


def _percent_change(initial, final) -> float | None:
    if initial in (None, 0) or final is None:
        return None
    return _round_float(100.0 * (final - initial) / initial, 4)


def geometry_relaxation_diagnostic(vasprun, *, stage_index: int | None = None) -> dict:
    """Residual stress and final-stage cell changes of one relaxation vasprun.xml."""

    ionic_steps = list(getattr(vasprun, "ionic_steps", None) or [])
    stress = ionic_steps[-1].get("stress") if ionic_steps else None
    rows = _matrix_rows(stress) if stress is not None else []
    payload: dict = {
        "status": "available",
        "stage_index": stage_index,
        "vasp_reported": {
            "converged_ionic": _bool_or_none(getattr(vasprun, "converged_ionic", None)),
            "converged_electronic": _bool_or_none(getattr(vasprun, "converged_electronic", None)),
            "criterion": "VASP ionic convergence (EDIFFG force criterion), as reported in vasprun.xml",
        },
        "ionic_steps": len(ionic_steps),
    }
    if len(rows) == 3 and all(len(row) == 3 for row in rows):
        pressure = (rows[0][0] + rows[1][1] + rows[2][2]) / 3.0
        largest = max(abs(value) for row in rows for value in row)
        reference = RESIDUAL_STRESS_REFERENCE_KBAR
        if abs(pressure) <= reference["pressure"] and largest <= reference["max_component"]:
            level = "within_reference"
        elif largest <= reference["review_above"]:
            level = "review"
        else:
            level = "large"
        payload["residual_stress"] = {
            "stress_tensor_kbar": [[_round_float(value, 4) for value in row] for row in rows],
            "hydrostatic_pressure_kbar": _round_float(pressure, 4),
            "max_abs_component_kbar": _round_float(largest, 4),
            "sign_convention": "vasprun.xml stress (VASP convention; positive pressure means the cell would expand)",
            "reference_kbar": dict(reference),
            "assessment": level,
            "assessment_basis": "independent diagnostic; not a VASP convergence criterion and never a failure",
        }
    else:
        payload["residual_stress"] = None
    initial = getattr(vasprun, "initial_structure", None)
    final = getattr(vasprun, "final_structure", None)
    if initial is not None and final is not None:
        start = _lattice_parameters(initial)
        end = _lattice_parameters(final)
        changes = {key: _percent_change(start[key], end[key]) for key in ("a", "b", "c", "volume")}
        payload["cell_change"] = {
            "initial": start,
            "final": end,
            "change_percent": changes,
            "angle_change_degrees": {
                key: _round_float(end[key] - start[key], 4) for key in ("alpha", "beta", "gamma")
            },
            "volume_change_review": (
                changes["volume"] is not None
                and abs(changes["volume"]) > FINAL_PASS_VOLUME_CHANGE_REVIEW_PERCENT
            ),
            "volume_change_review_percent": FINAL_PASS_VOLUME_CHANGE_REVIEW_PERCENT,
        }
    return payload


def _result_has_final_relaxation_stage(result_spec: dict | None) -> bool:
    stage_types = _workflow_stage_types(result_spec)
    if len(stage_types) >= 2 and stage_types[-1] == "phonon_forces":
        # Phonon workflows report the VASP results of the relax that produced
        # the phonon structure.
        return stage_types[-2] == "relax"
    return bool(stage_types and stage_types[-1] == "relax")


def _vasprun_parse_kwargs(
    *,
    parse_dos: bool,
    parse_eigenvalues: bool,
    legacy_eigen_arg: bool = False,
) -> dict:
    common = {
        "exception_on_bad_xml": False,
        "parse_potcar_file": False,
    }
    if parse_eigenvalues:
        return common

    eigen_key = "parse_eigen" if legacy_eigen_arg else "parse_eigenvalues"
    return {
        "parse_dos": parse_dos,
        eigen_key: False,
        **common,
    }


def _completion_status(context: dict) -> str:
    state = context.get("slurm_state") or "COMPLETED"
    exit_code = context.get("exit_code") or "0:0"
    return f"{state} (ExitCode {exit_code})"


def _source_file_bytes(paths: dict[str, str]) -> dict[str, int | None]:
    sizes = {}
    for key, path in paths.items():
        try:
            sizes[key] = os.path.getsize(path)
        except OSError:
            sizes[key] = None
    return sizes


def _source_bytes(paths: dict[str, str]) -> int:
    return sum(
        size
        for size in _source_file_bytes(paths).values()
        if isinstance(size, int)
    )


def _as_float_list(values: Any) -> list[float]:
    if values is None:
        return []

    try:
        iterable = list(values)
    except TypeError:
        return []

    converted = []
    for value in iterable:
        numeric = _float_or_none(value)
        if numeric is not None:
            converted.append(numeric)

    return converted


def _matrix_rows(values: Any) -> list[list[float]]:
    if values is None:
        return []

    if hasattr(values, "tolist"):
        values = values.tolist()

    try:
        rows = list(values)
    except TypeError:
        return []

    converted = []
    for row in rows:
        if hasattr(row, "tolist"):
            row = row.tolist()
        converted_row = _as_float_list(row)
        if converted_row:
            converted.append(converted_row)

    return converted


def _band_kpoint_count(band_structure, bands: dict) -> int | None:
    kpoints = getattr(band_structure, "kpoints", None)
    if kpoints:
        return len(kpoints)

    for matrix in bands.values():
        rows = _matrix_rows(matrix)
        if rows:
            return len(rows[0])

    return None


def _band_count(bands: dict) -> int | None:
    counts = [
        len(_matrix_rows(matrix))
        for matrix in bands.values()
    ]
    return max(counts) if counts else None


def _band_distances(band_structure, kpoint_count: int) -> list[float]:
    distances = _as_float_list(getattr(band_structure, "distance", None))
    if len(distances) == kpoint_count:
        return [_round_float(value) for value in distances]

    return [float(index) for index in range(kpoint_count)]


def _band_ticks(band_structure, x_values: list[float]) -> dict:
    tickvals: list[float] = []
    ticktext: list[str] = []
    kpoints = getattr(band_structure, "kpoints", None) or []

    for index, kpoint in enumerate(kpoints):
        if index >= len(x_values):
            break
        label = _format_kpoint_label(getattr(kpoint, "label", None))
        if not label:
            continue
        value = x_values[index]
        if tickvals and abs(tickvals[-1] - value) < 1e-8:
            labels = ticktext[-1].split("|")
            if label not in labels:
                ticktext[-1] = ticktext[-1] + "|" + label
            continue
        tickvals.append(value)
        ticktext.append(label)

    return {
        "tickvals": tickvals,
        "ticktext": ticktext,
    }


def _band_gap_summary(band_structure) -> dict:
    if band_structure is None:
        return {
            "band_gap_ev": None,
            "is_metal": None,
            "direct_gap": None,
        }

    band_gap = None
    direct_gap = None
    try:
        gap = band_structure.get_band_gap()
        band_gap = _round_float(_float_or_none(gap.get("energy")))
        direct_gap = bool(gap.get("direct")) if gap.get("direct") is not None else None
    except Exception:
        pass

    is_metal = None
    is_metal_fn = getattr(band_structure, "is_metal", None)
    if callable(is_metal_fn):
        try:
            is_metal = bool(is_metal_fn())
        except Exception:
            is_metal = None

    return {
        "band_gap_ev": band_gap,
        "is_metal": is_metal,
        "direct_gap": direct_gap,
    }


def _format_kpoint_label(label) -> str:
    text = str(label or "").strip()
    if not text:
        return ""

    return "|".join(
        _format_single_kpoint_label(part)
        for part in text.split("|")
    )


def _format_single_kpoint_label(label: str) -> str:
    text = label.strip().replace("$", "")
    gamma_tokens = {
        "\\Gamma",
        "\\gamma",
        "Gamma",
        "GAMMA",
        "gamma",
        "Γ",
    }
    return "Γ" if text in gamma_tokens else text


def _spin_label(spin) -> str:
    name = str(getattr(spin, "name", "") or "").strip().lower()
    text = str(spin or "").strip().lower()
    value = getattr(spin, "value", None)

    if value == -1 or name == "down" or "down" in text:
        return "Spin down"
    if value == 1 or name == "up" or "up" in text:
        return "Spin up"

    return str(spin)


def _is_spin_down(spin) -> bool:
    name = str(getattr(spin, "name", "") or "").strip().lower()
    text = str(spin or "").strip().lower()
    return getattr(spin, "value", None) == -1 or name == "down" or "down" in text


def _round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _float_or_none(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _bool_or_none(value) -> bool | None:
    if value is None:
        return None
    return bool(value)
