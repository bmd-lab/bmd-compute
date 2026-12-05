"""OUTCAR evidence of normal termination, ionic and electronic convergence.

``remote_result_parser.parse_result_paths`` used to build a full pymatgen
``Outcar`` and discard it, keeping only "did it parse". It now reads the
OUTCAR once for VASP's own statements and reports them as separately labelled
evidence in ``diagnostics.outcar_evidence``. The results summary is otherwise
unchanged: ``fixtures/vasp_outcar_evidence/acceptance_golden.json`` was
recorded at bmd-compute cf96c1e, before the change, from real VASP outputs.

Fixtures (``fixtures/vasp_outcar_evidence/``) are real VASP outputs from
pymatgen's test corpus (MIT licence, materialsproject/pymatgen test-files),
renamed:

- ``static_si``: static Si, VASP 5.2.12 (NSW 0, IBRION -1), with vasprun.xml
- ``relax_v5``: CG relaxation, 3 ionic steps, VASP 5.2.12, with vasprun.xml
- ``scan_relax_v6``: r2SCAN relaxation converged in 1 step, VASP 6.1.1, with vasprun.xml
- ``relax8_v6``: CG relaxation, 8 ionic steps, VASP 6.2.1 (OUTCAR.etest2)
- ``stopped_v5``: CG relaxation (NSW 200) halted by a soft stop after 1 step (OUTCAR.stopped)
- ``lepsilon_v5``: LEPSILON static whose linear-response loops also print
  "EDIFF is reached" after the ionic step (OUTCAR.lepsilon)

Truncated (walltime-kill) outputs are made in the tests by cutting these files;
an electronically unconverged ionic step is made by removing that step's
"EDIFF is reached" line, which is exactly what VASP leaves out when NELM is
exhausted.

To re-record the acceptance golden (only for a reviewed change of output):

    python tests/test_outcar_evidence.py --record
"""

from __future__ import annotations

import copy
import gzip
import json
import lzma
import sys
import warnings
from pathlib import Path

import pytest

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend.calculations.models import CalculationSpec, Purpose, Theory
from backend.remote_result_parser import parse_result_paths

FIXTURES = Path(__file__).parent / "fixtures" / "vasp_outcar_evidence"
GOLDEN = FIXTURES / "acceptance_golden.json"
MONITORING_SUCCESS = {"status": "success", "summary": "SUCCESS", "slurm_state": "COMPLETED", "exit_code": "0:0"}
ACCEPTANCE_CASES = {
    "static_si": Purpose.STATIC,
    "relax_v5": Purpose.RELAX,
    "scan_relax_v6": Purpose.RELAX,
}
OUTCAR_DIAGNOSTIC_KEYS = ("outcar_parsed", "outcar_error", "outcar_evidence")


def _result_paths(case: str, tmp_path: Path) -> dict[str, str]:
    from pymatgen.io.vasp import Poscar
    from pymatgen.io.vasp.outputs import Vasprun

    vasprun = FIXTURES / f"{case}.vasprun.xml.gz"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final = Vasprun(str(vasprun), parse_dos=False, parse_potcar_file=False).final_structure
    contcar = tmp_path / f"{case}.CONTCAR"
    Poscar(final).write_file(str(contcar))
    return {"contcar": str(contcar), "outcar": str(FIXTURES / f"{case}.OUTCAR.gz"), "vasprun": str(vasprun)}


def _parse(case: str, tmp_path: Path) -> dict:
    context = {**MONITORING_SUCCESS, "calculation_spec": CalculationSpec(ACCEPTANCE_CASES[case], Theory.PBE).to_dict()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parse_result_paths(_result_paths(case, tmp_path), context)


def _acceptance_view(result: dict, tmp_path: Path) -> dict:
    """The result without the OUTCAR diagnostics, with temporary paths normalised."""

    view = copy.deepcopy(result)
    for key in OUTCAR_DIAGNOSTIC_KEYS:
        view["diagnostics"].pop(key, None)
    return json.loads(json.dumps(view, sort_keys=True, default=str).replace(str(tmp_path), "<tmp>"))


@pytest.mark.parametrize("case", sorted(ACCEPTANCE_CASES))
def test_results_summary_is_unchanged_apart_from_outcar_diagnostics(case, tmp_path):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    result = _parse(case, tmp_path)
    assert _acceptance_view(result, tmp_path) == golden["results"][case]
    # A real OUTCAR is still reported as read, as the full pymatgen parse reported it.
    assert result["diagnostics"]["outcar_parsed"] is golden["outcar_parsed"][case] is True


def _record() -> None:
    import tempfile

    results, parsed = {}, {}
    for case in sorted(ACCEPTANCE_CASES):
        with tempfile.TemporaryDirectory() as tmp:
            result = _parse(case, Path(tmp))
            results[case] = _acceptance_view(result, Path(tmp))
            parsed[case] = result["diagnostics"]["outcar_parsed"]
    GOLDEN.write_text(json.dumps({"results": results, "outcar_parsed": parsed}, indent=1, sort_keys=True) + "\n",
                      encoding="utf-8")
    print(f"recorded {len(results)} cases to {GOLDEN}")


if __name__ == "__main__" and "--record" in sys.argv:
    _record()
