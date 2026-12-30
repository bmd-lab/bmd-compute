"""Validity of one USPEX relaxation step's VASP result as a fitness evaluation.

USPEX reads a candidate's energy and structure from the VASP files each
relaxation step leaves in its CalcFold. A VASP process that exits with status
0 has not thereby converged: VASP stops at ``NELM`` electronic steps or
``NSW`` ionic steps without an error. This module decides, after each step and
before USPEX sees the result, whether the step may count, following the lab's
stage-specific rules (6 Nov 2026, :data:`STEP_VALIDITY`):

* steps 1-3: electronic convergence required; reaching ``NSW`` is allowed;
* step 4: electronic and ionic convergence required;
* step 5: electronic convergence and a valid (finite) ranking energy required.

Every step also needs a finite final energy (part of the 6 Nov rule). Policy
version 2 (Lee Burton, 28 Dec 2026) is exactly that: VASP's exit status, a
readable ``vasprun.xml`` and these rules, nothing of BMD's own. Each result is
classified as one of:

``valid``
    VASP exited with status 0 and the evidence meets the step's criteria.
``not_assessed``
    VASP exited with status 0, but this module itself failed, or the step has
    no rule. The step counts, as VASP left it; the record says what was not
    assessed and why.
``invalid_convergence``
    VASP completed (status 0) and the evidence is readable, but a criterion
    fails: an unconverged electronic or ionic loop, or a missing or
    non-finite energy.
``execution_failed``
    VASP did not complete: a non-zero exit status, or the launcher stopped
    it. The evidence is not consulted for the decision.
``invalid_evidence``
    VASP exited with status 0 but ``vasprun.xml`` is missing, empty or cannot
    be read. pymatgen (2026.7.16) cannot read a truncated file (a killed run),
    one with no ionic step, or one without ``NELM``/``NSW``; the reason names
    pymatgen's error.

Steps classified ``valid`` or ``not_assessed`` count (:func:`counts`).

History: policy version 1 (v1.11.0, feb3628, and earlier) also required an
``OUTCAR`` whose last TOTEN agreed with ``vasprun.xml`` within 1e-5 eV and a
readable ``CONTCAR`` with as many atoms, refused evidence files larger than
512 MiB, and counted a failure of this module as invalid evidence (fail
closed). USPEX itself reads ``OUTCAR`` and ``CONTCAR``; what it cannot read is
its own verdict.

Evidence and definitions (the same as elsewhere in bmd-compute):

* ``vasprun.xml`` is parsed with pymatgen's ``Vasprun`` (no DOS,
  eigenvalues or POTCAR). Electronic convergence is
  ``Vasprun.converged_electronic`` (the final ionic step's SCF loop ended
  before ``NELM``) and ionic convergence is ``Vasprun.converged_ionic``
  (fewer ionic steps than ``NSW``, or a single point), the definitions BMD's
  result parser uses. A truncated ``vasprun.xml`` (a killed run) is malformed.
* The energy is the final ionic step's free energy ``e_fr_energy`` (F,
  ``TOTEN``), which is what USPEX ranks on (``incar_policy`` step 5).

The check is deterministic: it reads only ``vasprun.xml`` and uses no clock,
randomness or network.

This module is used only by the structure-search launch bridge
(``backend.structure_search.bridge.launcher``); ordinary BMD workflows never
call it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
from pathlib import Path
from typing import Any, Mapping

STEP_VALIDITY_POLICY_ID = "bmd_compute.structure_search_step_validity"
STEP_VALIDITY_POLICY_VERSION = 2

# Lab decision, 6 Nov 2026 (recorded in incar_policy.LAB_DECISIONS).
STEP_VALIDITY = (
    {"step": 1, "electronic_convergence": True, "ionic_convergence": False, "valid_energy": True},
    {"step": 2, "electronic_convergence": True, "ionic_convergence": False, "valid_energy": True},
    {"step": 3, "electronic_convergence": True, "ionic_convergence": False, "valid_energy": True},
    {"step": 4, "electronic_convergence": True, "ionic_convergence": True, "valid_energy": True},
    {"step": 5, "electronic_convergence": True, "ionic_convergence": False, "valid_energy": True},
)

VALID = "valid"
NOT_ASSESSED = "not_assessed"
INVALID_CONVERGENCE = "invalid_convergence"
EXECUTION_FAILED = "execution_failed"
INVALID_EVIDENCE = "invalid_evidence"
CLASSIFICATIONS = (VALID, NOT_ASSESSED, INVALID_CONVERGENCE, EXECUTION_FAILED, INVALID_EVIDENCE)
COUNTING_CLASSIFICATIONS = frozenset({VALID, NOT_ASSESSED})

LOGGER = logging.getLogger(__name__)

# Files USPEX reads after a VASP step. When a step does not count they are
# withheld from USPEX (renamed in the CalcFold, see withhold_outputs), so a
# stale or unconverged energy can never be read as a fitness.
USPEX_READ_FILES = ("OUTCAR", "OSZICAR", "CONTCAR", "vasprun.xml")
# Inputs kept with the archived evidence for the record.
RECORDED_INPUT_FILES = ("INCAR", "KPOINTS", "POSCAR")
# bmd-criterion: RC-001
WITHHELD_SUFFIX = ".bmd_invalid"

CALCFOLD_RECORD_FILE = "bmd_step_validity.jsonl"
ARCHIVE_DIR = "bmd_step_validity"

class _Evidence(Exception):
    """vasprun.xml is missing, empty or unreadable (classified as invalid_evidence)."""


def counts(classification: str) -> bool:
    """True if a step with this classification counts as a fitness evaluation."""

    return classification in COUNTING_CLASSIFICATIONS


def not_assessed(result: dict[str, Any], reason: str, *, where: str) -> dict[str, Any]:
    """Mark ``result`` not assessed: a BMD defect, logged at ERROR, never a withholding (Q6).

    The record carries ``convergence_assessment = {"status": "not_assessed", "defect": True,
    "reason": ...}`` so the defect is visible wherever the verdict is shown.
    """

    result["classification"] = NOT_ASSESSED
    result["reasons"] = []
    result["not_assessed"] = [reason]
    result["convergence_assessment"] = {"status": NOT_ASSESSED, "defect": True, "reason": reason}
    LOGGER.error("Step validity not assessed (BMD defect) for %s, step %s: %s", where, result.get("step"), reason)
    return result


def policy_for_step(step: int) -> Mapping[str, Any] | None:
    for row in STEP_VALIDITY:
        if row["step"] == step:
            return row
    return None


def policy_record() -> dict[str, Any]:
    return {
        "policy_id": STEP_VALIDITY_POLICY_ID,
        "policy_version": STEP_VALIDITY_POLICY_VERSION,
        "criteria": [dict(row) for row in STEP_VALIDITY],
        "electronic_convergence": "pymatgen Vasprun.converged_electronic (final ionic step)",
        "ionic_convergence": "pymatgen Vasprun.converged_ionic",
        "energy": "final ionic step e_fr_energy (TOTEN), finite",
        "evidence": "VASP's exit status and vasprun.xml only",
        "counts": sorted(COUNTING_CLASSIFICATIONS),
    }


def read_evidence(calcfold: Path) -> dict[str, Any]:
    """The convergence evidence of the VASP run in ``calcfold``.

    Raises ``_Evidence`` when ``vasprun.xml`` is missing, empty or cannot be read.
    ``free_energy_ev`` is None without a final energy.
    """

    import warnings

    from pymatgen.io.vasp import Vasprun

    vasprun_path = calcfold / "vasprun.xml"
    if not vasprun_path.is_file():
        raise _Evidence("vasprun.xml is missing")
    if vasprun_path.stat().st_size == 0:
        raise _Evidence("vasprun.xml is empty")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vasprun = Vasprun(
                str(vasprun_path), parse_dos=False, parse_eigen=False, parse_potcar_file=False
            )
    except Exception as exc:  # noqa: BLE001 - an unreadable vasprun.xml (truncated: a killed run)
        raise _Evidence(f"vasprun.xml cannot be read: {type(exc).__name__}: {exc}") from None
    steps = vasprun.ionic_steps
    parameters = vasprun.parameters
    energy = steps[-1].get("e_fr_energy")
    return {
        "converged_electronic": bool(vasprun.converged_electronic),
        "converged_ionic": bool(vasprun.converged_ionic),
        "ionic_steps": len(steps),
        "final_electronic_steps": len(steps[-1].get("electronic_steps") or []),
        "nelm": int(parameters["NELM"]),
        "nsw": int(parameters["NSW"]),
        "free_energy_ev": None if energy is None else float(energy),
        "natoms": len(vasprun.final_structure),
    }


def evaluate_step(step: int, calcfold: Path, *, returncode: int | None, stopped: bool = False) -> dict[str, Any]:
    """Classify one finished step. Never raises; a failure of this module is ``not_assessed`` (Q6)."""

    calcfold = Path(calcfold)
    policy = policy_for_step(step)
    result: dict[str, Any] = {
        "policy_id": STEP_VALIDITY_POLICY_ID,
        "policy_version": STEP_VALIDITY_POLICY_VERSION,
        "step": step,
        "criteria": dict(policy) if policy is not None else None,
        "returncode": returncode,
        "classification": None,
        "reasons": [],
        "evidence": None,
    }
    if stopped or returncode is None or returncode != 0:
        result["classification"] = EXECUTION_FAILED
        result["reasons"].append(
            "the launcher stopped the step" if stopped or returncode is None
            else f"VASP exited with status {returncode}"
        )
        return result
    if policy is None:
        return not_assessed(result, f"no validity rule for step {step}", where=str(calcfold))
    try:
        evidence = read_evidence(calcfold)
    except _Evidence as exc:
        result["classification"] = INVALID_EVIDENCE
        result["reasons"].append(str(exc))
        return result
    except Exception as exc:  # noqa: BLE001 - Q6: never withhold on BMD's own failure
        return not_assessed(result, f"the validity check could not complete: {type(exc).__name__}: {exc}",
                            where=str(calcfold))
    result["evidence"] = evidence

    energy = evidence["free_energy_ev"]
    if energy is None or not math.isfinite(energy):
        result["classification"] = INVALID_CONVERGENCE
        result["reasons"] = ["vasprun.xml has no final free energy" if energy is None
                             else "the final energy is not finite"]
        return result

    reasons = []
    if policy["electronic_convergence"] and not evidence["converged_electronic"]:
        reasons.append(
            f"electronic loop not converged: the final ionic step used "
            f"{evidence['final_electronic_steps']} of NELM = {evidence['nelm']} electronic steps"
        )
    if policy["ionic_convergence"] and not evidence["converged_ionic"]:
        reasons.append(
            f"ionic relaxation not converged: {evidence['ionic_steps']} ionic steps reached "
            f"NSW = {evidence['nsw']}"
        )
    result["classification"] = INVALID_CONVERGENCE if reasons else VALID
    result["reasons"] = reasons
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# bmd-criterion: RC-001
def withhold_outputs(calcfold: Path, archive_dir: Path, request_id: str) -> list[dict[str, Any]]:
    """Archive the step's files and withhold the ones USPEX reads.

    Each of :data:`USPEX_READ_FILES` and :data:`RECORDED_INPUT_FILES` present
    in ``calcfold`` is copied unchanged into ``archive_dir``; then each of
    :data:`USPEX_READ_FILES` is renamed in the CalcFold to
    ``<name>.bmd_invalid.<request_id>``. Nothing is deleted or rewritten:
    the original bytes stay both in the CalcFold (renamed) and in the archive.
    """

    calcfold = Path(calcfold)
    archive_dir = Path(archive_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for name in (*USPEX_READ_FILES, *RECORDED_INPUT_FILES):
        source = calcfold / name
        if not source.is_file():
            continue
        shutil.copy2(source, archive_dir / name)
        entry = {"name": name, "bytes": source.stat().st_size, "sha256": _sha256(source)}
        if name in USPEX_READ_FILES:
            # bmd-criterion: RC-001
            withheld = calcfold / f"{name}{WITHHELD_SUFFIX}.{request_id}"
            # bmd-criterion: RC-001
            os.replace(source, withheld)
            # bmd-criterion: RC-001
            entry["withheld_as"] = withheld.name
        files.append(entry)
    return files


def write_json_atomically(path: Path, value: Mapping[str, Any]) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


__all__ = [
    "ARCHIVE_DIR",
    "CALCFOLD_RECORD_FILE",
    "CLASSIFICATIONS",
    "COUNTING_CLASSIFICATIONS",
    "EXECUTION_FAILED",
    "INVALID_CONVERGENCE",
    "INVALID_EVIDENCE",
    "NOT_ASSESSED",
    "RECORDED_INPUT_FILES",
    "STEP_VALIDITY",
    "STEP_VALIDITY_POLICY_ID",
    "STEP_VALIDITY_POLICY_VERSION",
    "USPEX_READ_FILES",
    "VALID",
    "WITHHELD_SUFFIX",
    "counts",
    "evaluate_step",
    "not_assessed",
    "policy_for_step",
    "policy_record",
    "read_evidence",
    "withhold_outputs",
    "write_json_atomically",
]
