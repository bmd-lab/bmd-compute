"""The KSPACING of a candidate's next MP24 step (INCAR policy 6).

Run by the launch bridge as a subprocess, with the search job's own Python
(POWER's pymatgen environment), after a candidate's step 3 or step 4 has
finished and counted::

    python -m backend.structure_search.bridge.kspacing_check CALCFOLD NEXT_STEP

MP24 chooses each job's ``KSPACING`` from the previous job's band gap
(``MP24RelaxSet.kspacing_update``: 0.22 for a metal, rising with the gap to
0.44 at 4.5 eV and 0.5 above). atomate2 does this between jobs by building
the next job's input set with ``prev_dir`` set to the previous job's
directory. This check does the same with the next step's own input set
generator (``incar_policy.mp24_input_set_generator``, the generator of BMD's
ordinary r2SCAN-standard runs), so the gap rule, ``bandgap_tol`` and the
interpolation are pymatgen's own, called and never retyped.

The previous run's ``vasprun.xml`` and ``OUTCAR`` are copied into an empty
temporary directory first. pymatgen picks ``max(glob("OUTCAR*"))`` when
there is no ``OUTCAR.gz``, and a CalcFold that USPEX reuses can hold an
earlier candidate's withheld ``OUTCAR.bmd_invalid.<id>``; the copy makes sure
the gap is read from this run's files only, as atomate2 reads them from a
job directory that holds one run.

It prints one JSON object. Exit status 0 with ``"status": "computed"`` or
``"status": "unreadable_previous_run"``; any other exit status means the
check itself could not run. The launcher stays standard-library only;
pymatgen is loaded here, in the child process.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

PREVIOUS_RUN_FILES = ("vasprun.xml", "OUTCAR")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def next_step_kspacing(calcfold: Path, next_step: int) -> dict[str, Any]:
    """KSPACING of ``next_step`` from the run in ``calcfold``, as MP24's input set computes it."""

    import pymatgen.core

    from backend.structure_search import incar_policy

    # bmd-criterion: none - input validation or input generation before any VASP run; judges no result
    if next_step not in incar_policy.KSPACING_STEPS or next_step == incar_policy.KSPACING_STEPS[0]:
        raise ValueError(f"step {next_step} does not take its KSPACING from a previous step")
    calcfold = Path(calcfold)
    read = {}
    with tempfile.TemporaryDirectory(prefix="bmd-kspacing-") as scratch:
        for name in PREVIOUS_RUN_FILES:
            source = calcfold / name
            if not source.is_file():
                return {"status": "unreadable_previous_run", "error": f"{name} is missing"}
            read[name] = {"bytes": source.stat().st_size, "sha256": _sha256(source)}
            shutil.copyfile(source, Path(scratch) / name)
        generator = incar_policy.mp24_input_set_generator(next_step)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                incar = generator.get_input_set(prev_dir=scratch, potcar_spec=True).incar
        except Exception as exc:  # noqa: BLE001 - an unreadable run is reported, never guessed
            return {"status": "unreadable_previous_run", "error": f"{type(exc).__name__}: {exc}", "read": read}
    kspacing = incar.get("KSPACING")
    if not isinstance(kspacing, (int, float)) or isinstance(kspacing, bool) or not kspacing > 0:
        return {"status": "unreadable_previous_run", "error": f"the input set gave KSPACING {kspacing!r}",
                "read": read}
    return {
        "status": "computed",
        "for_step": next_step,
        "kspacing": float(kspacing),
        "bandgap_ev": None if generator.bandgap is None else float(generator.bandgap),
        "bandgap_tol_ev": float(generator.bandgap_tol),
        "input_set": f"{type(generator).__module__}.{type(generator).__qualname__}",
        "rule": "kspacing_update of the next step's MP24 input set, prev_dir = this run",
        "read": read,
        "pymatgen_version": getattr(pymatgen.core, "__version__", None),
    }


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2 or not args[1].isdigit():
        print("usage: python -m backend.structure_search.bridge.kspacing_check CALCFOLD NEXT_STEP", file=sys.stderr)
        return 2
    print(json.dumps(next_step_kspacing(Path(args[0]), int(args[1])), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
