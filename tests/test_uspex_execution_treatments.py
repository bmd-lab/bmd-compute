"""The execution analyser checks the executable and INCAR every step actually ran against the frozen plan.

For a search BMD applies treatments to (Au: SOC on step 5), the archived step records must show vasp_ncl
on step 5 with the plan's INCAR_5 plus the candidate's MAGMOM, and vasp_std with the plan's INCAR on
steps 1-4. For Si, every step vasp_std with exactly the plan's INCAR.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ANALYSER = Path(__file__).resolve().parents[1] / "reference" / "uspex_pilot" / "execution_validation" / \
    "analyze_execution.py"
INCARS = {f"INCAR_{n}": f"STEP_TAG = {n}\n" for n in range(1, 6)}
AU_TREATMENTS = {
    "applied": [{"consideration_id": "soc.heavy_elements"}],
    "steps": [{"step": n, "executable": "vasp_std", "start_moments": None} for n in range(1, 5)]
    + [{"step": 5, "executable": "vasp_ncl", "start_moments": {"Au": [0.0, 0.0, 0.0]}}],
}
POSCAR_AU2 = "Au2\n1.0\n3 0 0\n0 3 0\n0 0 3\nAu\n2\nDirect\n0 0 0\n.5 .5 .5\n"


def load_analyser():
    spec = importlib.util.spec_from_file_location("analyze_execution_treatments", ANALYSER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _step(files: Path, request: str, step: int, executable: str, incar: str | None, appended: str | None):
    folder = files / "search" / "bmd_evidence" / "steps" / request
    folder.mkdir(parents=True)
    launch = {"argv": ["srun", "-n", "16", executable], **({"incar_appended": appended} if appended else {})}
    (folder / "record.json").write_text(json.dumps({"id": request, "step": step, "launch": launch}))
    (folder / "POSCAR").write_text(POSCAR_AU2)
    if incar is not None:
        (folder / "INCAR").write_text(incar)


def _au_chain(files: Path, *, step5_executable="vasp_ncl", step5_incar=None, appended="MAGMOM = 6*0"):
    for n in range(1, 5):
        _step(files, f"r{n}", n, "vasp_std", INCARS[f"INCAR_{n}"], None)
    _step(files, "r5", 5, step5_executable,
          step5_incar if step5_incar is not None else INCARS["INCAR_5"] + "MAGMOM = 6*0\n", appended)


def test_au_steps_ran_the_plans_executables_and_incars(tmp_path):
    analyser = load_analyser()
    _au_chain(tmp_path)
    status, detail = analyser.treatment_execution(tmp_path, {"incar_texts": INCARS, "treatments": AU_TREATMENTS})
    assert status == analyser.VERIFIED, detail
    assert detail["executables_by_step"]["5"] == {"vasp_ncl": 1}
    assert detail["treatments"] == ["soc.heavy_elements"]


@pytest.mark.parametrize(("change", "problem"), [
    ({"step5_executable": "vasp_std"}, "ran vasp_std"),
    ({"step5_incar": INCARS["INCAR_5"] + "MAGMOM = 6*1\n", "appended": "MAGMOM = 6*1"}, "appended"),
    ({"step5_incar": "OTHER = 1\nMAGMOM = 6*0\n"}, "not the plan's INCAR_5"),
])
def test_a_wrong_executable_moment_or_incar_fails(tmp_path, change, problem):
    analyser = load_analyser()
    _au_chain(tmp_path, **change)
    status, detail = analyser.treatment_execution(tmp_path, {"incar_texts": INCARS, "treatments": AU_TREATMENTS})
    assert status == analyser.FAILED
    assert any(problem in text for text in detail["problems"]), detail


def test_si_steps_run_vasp_std_with_the_plans_incar_only(tmp_path):
    analyser = load_analyser()
    for n in range(1, 6):
        _step(tmp_path, f"r{n}", n, "vasp_std", INCARS[f"INCAR_{n}"], None)
    assert analyser.treatment_execution(tmp_path, {"incar_texts": INCARS, "treatments": None})[0] == analyser.VERIFIED
    _step(tmp_path, "extra", 5, "vasp_std", INCARS["INCAR_5"] + "MAGMOM = 2*0.6\n", "MAGMOM = 2*0.6")
    assert analyser.treatment_execution(tmp_path, {"incar_texts": INCARS, "treatments": None})[0] == analyser.FAILED


def test_records_without_an_archived_incar_are_missing(tmp_path):
    analyser = load_analyser()
    _step(tmp_path, "r1", 1, "vasp_std", None, None)
    assert analyser.treatment_execution(tmp_path, {"incar_texts": INCARS, "treatments": None})[0] == analyser.MISSING


def test_the_collector_copies_archived_incars():
    text = (ANALYSER.parent / "power_execution_evidence.sh").read_text()
    assert '("record.json", "POSCAR", "CONTCAR", "INCAR")' in text
