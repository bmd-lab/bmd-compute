"""Read-only reader of phase-diagram statics, executed on POWER by the remote Python.

This module is sent as source to the remote interpreter (like
``backend/remote_result_parser.py``) and must stay self-contained: standard
library plus pymatgen, imported lazily. It only reads files. It never writes,
submits or changes anything on POWER.

``read_static_outputs`` reads, for each requested result directory, the
static's ``vasprun.xml`` and ``KPOINTS`` and returns the energy, the
composition, the parameters needed for the hull compatibility check, whether a
KPOINTS file exists and its text, and the INCAR's own ``KSPACING`` (read from the
INCAR only: vasprun's merged parameters report VASP's default 0.5 even when a
KPOINTS file set the mesh). KPOINTS is read whole: it is VASP's own input, and
an explicit k-point list can be long. (Up to v1.11.0, feb3628, a KPOINTS file
over 64 KiB was silently left out of the record.)

A static VASP did not converge electronically returns no values, only
NOT_CONVERGED_STATEMENT (Lee Burton, 28 Dec 2026; up to v1.11.0 its values were
returned with ``electronic_converged`` False). When VASP's output gives no
readable verdict the values are returned with ``convergence_assessment``
(not assessed, a BMD defect).
"""

from __future__ import annotations

import math
import os

NOT_CONVERGED_STATEMENT = "VASP did not converge this stage (electronic: NELM reached); no result is provided"

def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _read_one(output_dir):
    record = {"output_dir": output_dir}
    vasprun_path = os.path.join(output_dir, "vasprun.xml")
    kpoints_path = os.path.join(output_dir, "KPOINTS")
    if not os.path.isfile(vasprun_path):
        record["error"] = "no vasprun.xml"
        return record
    record["kpoints_file"] = os.path.isfile(kpoints_path)
    try:
        if os.path.isfile(kpoints_path):
            with open(kpoints_path, encoding="utf-8", errors="replace") as handle:
                record["kpoints_text"] = handle.read()
    except OSError as exc:
        record["kpoints_read_error"] = "KPOINTS could not be read: " + type(exc).__name__
    try:
        from pymatgen.io.vasp import Vasprun

        vasprun = Vasprun(
            vasprun_path,
            parse_dos=False,
            parse_eigen=False,
            parse_projected_eigen=False,
            parse_potcar_file=False,
            exception_on_bad_xml=True,
        )
    except Exception as exc:
        record["error"] = "vasprun.xml incomplete or unreadable: " + type(exc).__name__
        return record
    try:
        converged = vasprun.converged_electronic
        assessment_reason = None if converged is not None else "converged_electronic not reported"
    except Exception as exc:
        converged = None
        assessment_reason = "converged_electronic could not be read: " + type(exc).__name__
    # bmd-criterion: RC-012
    if converged is False:
        record.pop("kpoints_text", None)
        record.pop("kpoints_file", None)
        record.pop("kpoints_read_error", None)
        record["not_converged"] = NOT_CONVERGED_STATEMENT
        return record
    if assessment_reason is not None:
        record["convergence_assessment"] = {"status": "not_assessed", "defect": True, "reason": assessment_reason}
    final = vasprun.final_structure
    initial = vasprun.initial_structure
    parameters = vasprun.parameters or {}
    incar = vasprun.incar or {}

    def parameter(name):
        value = incar.get(name, parameters.get(name))
        if isinstance(value, (list, tuple)):
            return [v if isinstance(v, (str, bool, int)) else _finite(v) for v in value]
        if isinstance(value, (str, bool, int)) or value is None:
            return value
        return _finite(value)

    record.update(
        {
            "final_energy_ev": _finite(vasprun.final_energy),
            "natoms": len(final),
            "composition": {el.symbol: float(amt) for el, amt in final.composition.items()},
            "electronic_converged": None if converged is None else bool(converged),
            "ionic_steps": len(vasprun.ionic_steps),
            "initial_lattice": [list(map(float, row)) for row in initial.lattice.matrix],
            "atomic_symbols": list(vasprun.atomic_symbols),
            "potcar_symbols": list(vasprun.potcar_symbols or []),
            "incar_kspacing": _finite(incar.get("KSPACING")) if incar.get("KSPACING") is not None else None,
            "parameters": {
                name: parameter(name)
                for name in ("GGA", "METAGGA", "LHFCALC", "LDAU", "LDAUU", "LDAUL", "ISPIN", "ENCUT", "IVDW", "LNONCOLLINEAR", "LSORBIT")
            },
        }
    )
    return record


def read_static_outputs(output_dirs):
    return {"outputs": [_read_one(output_dir) for output_dir in output_dirs]}
