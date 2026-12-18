"""Read-only scan of finished BMD runs, executed on POWER by the remote Python.

This module is sent as source to the remote interpreter (like
``backend/remote_result_parser.py``) and must stay self-contained: standard
library plus pymatgen, imported lazily. It only reads files. It never writes,
submits or changes anything on POWER.

Two entry points, each one ``run_python`` call over one SSH connection:

``scan_job_records``
    Reads BMD job records (``<logs_dir>/job_<ID>.json``), newest first, and
    keeps the runs whose submitted structure contains only elements of the
    requested chemical system. Returns a trimmed copy of each run's submission
    specification so that BMD Compute can decide locally, with its own code,
    which recipe the run used and where its final result directory is.

``read_static_outputs``
    For each requested result directory, reads the final static's
    ``vasprun.xml`` and ``KPOINTS`` and returns the energy, the composition,
    the parameters needed for the compatibility check and the KPOINTS text.
"""

from __future__ import annotations

import glob
import json
import math
import os

# Bounds: the page must stay responsive however many runs the workspace holds.
MAX_JOB_RECORDS = 3000
MAX_JOB_RECORD_BYTES = 4 * 1024 * 1024
MAX_KPOINTS_BYTES = 64 * 1024


def _composition_elements(structure_spec):
    """Element symbols of a submitted structure, or None if it cannot be read."""

    if not isinstance(structure_spec, dict):
        return None
    if structure_spec.get("type") != "pasted_text":
        return None
    text = structure_spec.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    fmt = (structure_spec.get("format") or "poscar").lower()
    try:
        from pymatgen.core import Structure

        structure = Structure.from_str(text, fmt="cif" if fmt == "cif" else "poscar")
    except Exception:
        return None
    return sorted({site.specie.symbol for site in structure})


def scan_job_records(logs_dir, elements, max_records=MAX_JOB_RECORDS):
    wanted = set(elements)
    paths = glob.glob(os.path.join(logs_dir, "job_*.json"))
    try:
        paths.sort(key=os.path.getmtime, reverse=True)
    except OSError:
        paths.sort(reverse=True)
    truncated = len(paths) > max_records
    runs = []
    seen_run_dirs = set()
    unreadable = 0
    for path in paths[:max_records]:
        try:
            if os.path.getsize(path) > MAX_JOB_RECORD_BYTES:
                unreadable += 1
                continue
            with open(path, encoding="utf-8") as handle:
                state = json.load(handle)
        except Exception:
            unreadable += 1
            continue
        if not isinstance(state, dict):
            unreadable += 1
            continue
        spec = state.get("submission_spec")
        if not isinstance(spec, dict):
            continue
        flow_spec = spec.get("flow_spec") or {}
        run_dir = (spec.get("paths") or {}).get("run_dir") or state.get("run_dir")
        if not run_dir or run_dir in seen_run_dirs:
            continue
        found = _composition_elements(flow_spec.get("structure"))
        if not found or not set(found) <= wanted:
            continue
        seen_run_dirs.add(run_dir)
        runs.append(
            {
                "job_id": str(state.get("job_id") or os.path.basename(path)[4:-5]),
                "elements": found,
                "submission_spec": {
                    "flow_spec": flow_spec,
                    "paths": spec.get("paths") or {"run_dir": run_dir},
                    "potcar": {"functional": (spec.get("potcar") or {}).get("functional")},
                    "runner": {"python": (spec.get("runner") or {}).get("python")},
                },
            }
        )
    return {
        "records_seen": min(len(paths), max_records),
        "records_total": len(paths),
        "truncated": truncated,
        "unreadable": unreadable,
        "runs": runs,
    }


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
    try:
        if os.path.isfile(kpoints_path) and os.path.getsize(kpoints_path) <= MAX_KPOINTS_BYTES:
            with open(kpoints_path, encoding="utf-8", errors="replace") as handle:
                record["kpoints_text"] = handle.read()
    except OSError:
        pass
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
            "electronic_converged": bool(vasprun.converged_electronic),
            "ionic_steps": len(vasprun.ionic_steps),
            "initial_lattice": [list(map(float, row)) for row in initial.lattice.matrix],
            "atomic_symbols": list(vasprun.atomic_symbols),
            "potcar_symbols": list(vasprun.potcar_symbols or []),
            "parameters": {
                name: parameter(name)
                for name in ("GGA", "METAGGA", "LHFCALC", "LDAU", "LDAUU", "LDAUL", "ISPIN", "ENCUT")
            },
        }
    )
    return record


def read_static_outputs(output_dirs):
    return {"outputs": [_read_one(output_dir) for output_dir in output_dirs]}
