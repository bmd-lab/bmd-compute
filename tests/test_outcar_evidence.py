"""Termination and convergence as reported by VASP in OUTCAR (diagnostics, not validation).

``remote_result_parser.parse_result_paths`` used to build a full pymatgen
``Outcar`` and discard it, keeping only "did it parse". It now reads the
OUTCAR once for VASP's own statements and reports them, labelled as reported
by VASP, in ``diagnostics.outcar_evidence``. They are not an independent
validation and are not used to accept a calculation. The results summary is otherwise
unchanged: ``fixtures/vasp_outcar_evidence/acceptance_golden.json`` was
recorded with the parser of bmd-compute 71c9592 (unchanged since cf96c1e), before
the change, from real VASP outputs.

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
# History: re-recorded in v2.0.0 (``--record``, on Linux). The two relaxation
# cases gained only the ``geometry_relaxation`` block: the plain residual stress
# and cell change are now reported for every final relaxation (up to v1.11.0,
# feb3628, only for plans with a plane_wave_cutoff record). Nothing else changed.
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
    text = json.dumps(view, sort_keys=True, default=str)
    return json.loads(text.replace(str(tmp_path), "<tmp>").replace(str(FIXTURES), "<fixtures>"))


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



# --------------------------------------------------------------------------- evidence

import bz2  # noqa: E402

from backend import remote_result_parser  # noqa: E402
from backend.remote_result_parser import outcar_termination_evidence  # noqa: E402

STATIC = {"NSW": 0, "IBRION": -1}
RELAX = {"NSW": 99, "IBRION": 2}
EVIDENCE_KEYS = (
    "readable",
    "normal_termination",
    "ionic_steps",
    "electronic_converged_final_step",
    "electronic_unconverged_steps",
    "ionic_relaxation",
    "ionic_converged",
)
EDIFF_LINE = b"aborting loop because EDIFF is reached"


def _raw(name: str) -> bytes:
    path = FIXTURES / name
    opener = {".gz": gzip.open, ".xz": lzma.open}.get(path.suffix, open)
    with opener(path, "rb") as handle:
        return handle.read()


def _write(tmp_path: Path, name: str, data: bytes) -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def _evidence(path, parameters):
    evidence = outcar_termination_evidence(path, parameters=parameters)
    assert evidence["source"] == "OUTCAR" and evidence["reported_by"] == "VASP"
    assert evidence["independent_validation"] is False and evidence["used_for_acceptance"] is False
    return tuple(evidence[key] for key in EVIDENCE_KEYS)


@pytest.mark.parametrize(
    ("name", "parameters", "expected"),
    [
        # readable, normal termination, steps, final-step SCF, unconverged SCF steps, relaxation, ionic converged
        ("static_si.OUTCAR.gz", STATIC, (True, True, 1, True, 0, False, None)),
        ("lepsilon_v5.OUTCAR.xz", STATIC, (True, True, 1, True, 0, False, None)),
        ("relax_v5.OUTCAR.gz", RELAX, (True, True, 3, True, 0, True, True)),
        ("scan_relax_v6.OUTCAR.gz", RELAX, (True, True, 1, True, 0, True, True)),
        ("relax8_v6.OUTCAR.gz", RELAX, (True, True, 8, True, 0, True, True)),
        # Soft stop: VASP exits normally, but the relaxation did not reach EDIFFG.
        ("stopped_v5.OUTCAR.xz", RELAX, (True, True, 1, True, 0, True, False)),
    ],
)
def test_completed_outputs(name, parameters, expected):
    assert _evidence(str(FIXTURES / name), parameters) == expected


TIMING = b"General timing and accounting informations for this job"
REACHED = b"reached required accuracy - stopping structural energy minimisation"


def _cut_before_line(data: bytes, marker: bytes, *, last: bool = True) -> bytes:
    """The file as a kill leaves it just before VASP wrote the line containing ``marker``."""

    index = data.rindex(marker) if last else data.index(marker)
    return data[: data.rindex(b"\n", 0, index) + 1]


@pytest.mark.parametrize(
    ("name", "parameters", "cut", "expected"),
    [
        # Killed after the relaxation converged, before VASP's normal exit.
        ("relax8_v6.OUTCAR.gz", RELAX, TIMING, (True, False, 8, True, 0, True, True)),
        # Killed before VASP reported EDIFFG reached.
        ("relax8_v6.OUTCAR.gz", RELAX, REACHED, (True, False, 8, True, 0, True, False)),
        ("relax_v5.OUTCAR.gz", RELAX, REACHED, (True, False, 3, True, 0, True, False)),
        # Killed during the final ionic step's SCF loop.
        ("relax8_v6.OUTCAR.gz", RELAX, EDIFF_LINE, (True, False, 7, True, 0, True, False)),
        ("relax_v5.OUTCAR.gz", RELAX, EDIFF_LINE, (True, False, 2, True, 0, True, False)),
        # Static killed before its normal exit, and during its only SCF loop.
        ("static_si.OUTCAR.gz", STATIC, TIMING, (True, False, 1, True, 0, False, None)),
        ("static_si.OUTCAR.gz", STATIC, EDIFF_LINE, (True, False, 0, None, 0, False, None)),
    ],
)
def test_truncated_outputs(tmp_path, name, parameters, cut, expected):
    path = _write(tmp_path, "OUTCAR", _cut_before_line(_raw(name), cut))
    assert _evidence(path, parameters) == expected


@pytest.mark.parametrize(
    ("fraction", "expected"),
    [
        (0.50, (True, False, 4, True, 0, True, False)),
        (0.25, (True, False, 1, True, 0, True, False)),
        (0.02, (True, False, 0, None, 0, True, False)),
    ],
)
def test_truncated_at_arbitrary_points(tmp_path, fraction, expected):
    data = _raw("relax8_v6.OUTCAR.gz")
    assert _evidence(_write(tmp_path, "OUTCAR", data[: int(len(data) * fraction)]), RELAX) == expected


def _without_ediff_before_step(data: bytes, step: int) -> bytes:
    """Remove the SCF 'EDIFF is reached' line of ionic step ``step`` (1-based), as VASP omits it at NELM."""

    position = -1
    marker = b"FREE ENERGIE OF THE ION-ELECTRON SYSTEM"
    for _ in range(step):
        position = data.index(marker, position + 1)
    line_start = data.rindex(EDIFF_LINE, 0, position)
    line_start = data.rindex(b"\n", 0, line_start) + 1
    line_end = data.index(b"\n", line_start) + 1
    return data[:line_start] + data[line_end:]


def test_electronically_unconverged_final_step(tmp_path):
    data = _without_ediff_before_step(_raw("relax8_v6.OUTCAR.gz"), 8)
    assert _evidence(_write(tmp_path, "OUTCAR", data), RELAX) == (True, True, 8, False, 1, True, True)


def test_electronically_unconverged_intermediate_step(tmp_path):
    data = _without_ediff_before_step(_raw("relax8_v6.OUTCAR.gz"), 3)
    assert _evidence(_write(tmp_path, "OUTCAR", data), RELAX) == (True, True, 8, True, 1, True, True)


def test_electronically_unconverged_static(tmp_path):
    data = _without_ediff_before_step(_raw("static_si.OUTCAR.gz"), 1)
    assert _evidence(_write(tmp_path, "OUTCAR", data), STATIC) == (True, True, 1, False, 1, False, None)


def test_linear_response_loops_do_not_count_as_scf_convergence(tmp_path):
    data = _raw("lepsilon_v5.OUTCAR.xz")
    assert data.count(EDIFF_LINE) == 12  # one SCF loop, then linear-response loops
    unconverged = _without_ediff_before_step(data, 1)
    assert unconverged.count(EDIFF_LINE) == 11
    assert _evidence(_write(tmp_path, "OUTCAR", unconverged), STATIC) == (True, True, 1, False, 1, False, None)


@pytest.mark.parametrize(
    ("parameters", "relaxation"),
    [
        ({"NSW": 99, "IBRION": 1}, True),
        ({"NSW": 99, "IBRION": 3}, True),
        ({"NSW": 0, "IBRION": 2}, False),  # no ionic steps requested
        ({"NSW": 50, "IBRION": 0}, False),  # molecular dynamics
        ({"NSW": 1, "IBRION": 6}, False),  # finite differences
        ({"NSW": 1, "IBRION": 8}, False),  # DFPT
        ({"NSW": "99", "IBRION": "2"}, True),
        ({}, None),
        (None, None),
        ({"NSW": None, "IBRION": 2}, None),
    ],
)
def test_ionic_convergence_applies_only_to_relaxations(parameters, relaxation):
    evidence = outcar_termination_evidence(str(FIXTURES / "relax_v5.OUTCAR.gz"), parameters=parameters)
    assert evidence["ionic_relaxation"] is relaxation
    assert evidence["ionic_converged"] is (True if relaxation else None)
    assert evidence["normal_termination"] is True and evidence["electronic_converged_final_step"] is True


@pytest.mark.parametrize(
    ("content", "error"),
    [
        (None, "No OUTCAR was found."),
        (b"", "OUTCAR is empty."),
        (b"slurmstepd: error: *** JOB 123 ON n001 CANCELLED DUE TO TIME LIMIT ***\n", "The file is not a VASP OUTCAR."),
        (b"\x1f\x8b\x08\x00not really gzip", "OUTCAR could not be read: "),
    ],
)
def test_unreadable_outcar(tmp_path, content, error):
    name = "OUTCAR.gz" if content and content.startswith(b"\x1f\x8b") else "OUTCAR"
    path = str(tmp_path / name) if content is None else _write(tmp_path, name, content)
    evidence = outcar_termination_evidence(path, parameters=RELAX)
    assert evidence["readable"] is False
    assert evidence["error"].startswith(error)
    assert all(evidence[key] is None for key in EVIDENCE_KEYS[1:5]) and evidence["ionic_converged"] is None
    assert outcar_termination_evidence(None, parameters=RELAX)["error"] == "No OUTCAR was found."


def test_compression_does_not_change_the_evidence(tmp_path):
    data = _raw("relax8_v6.OUTCAR.gz")
    expected = _evidence(_write(tmp_path, "OUTCAR", data), RELAX)
    for name, packed in (
        ("OUTCAR.gz", gzip.compress(data)),
        ("OUTCAR.bz2", bz2.compress(data)),
        ("OUTCAR.xz", lzma.compress(data)),
    ):
        assert _evidence(_write(tmp_path, name, packed), RELAX) == expected


@pytest.mark.parametrize("block_bytes", [7, 41, 64, 1000, 65536])
def test_markers_split_across_read_blocks_are_counted_once(monkeypatch, block_bytes):
    monkeypatch.setattr(remote_result_parser, "_OUTCAR_READ_BYTES", block_bytes)
    for name, parameters, expected in (
        ("relax8_v6.OUTCAR.gz", RELAX, (True, True, 8, True, 0, True, True)),
        ("lepsilon_v5.OUTCAR.xz", STATIC, (True, True, 1, True, 0, False, None)),
    ):
        assert _evidence(str(FIXTURES / name), parameters) == expected


def test_outcar_evidence_never_changes_the_results_summary(tmp_path):
    """A truncated, electronically unconverged OUTCAR changes only the OUTCAR diagnostics."""

    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["results"]["relax_v5"]
    paths = _result_paths("relax_v5", tmp_path)
    damaged = _without_ediff_before_step(_raw("relax_v5.OUTCAR.gz"), 3)
    paths["outcar"] = _write(tmp_path, "OUTCAR", _cut_before_line(damaged, REACHED))
    context = {**MONITORING_SUCCESS, "calculation_spec": CalculationSpec(Purpose.RELAX, Theory.PBE).to_dict()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = parse_result_paths(paths, context)
    view = _acceptance_view(result, tmp_path)
    view["files"]["outcar"] = golden["files"]["outcar"]
    assert view == golden
    evidence = result["diagnostics"]["outcar_evidence"]
    assert (evidence["normal_termination"], evidence["electronic_converged_final_step"], evidence["ionic_converged"]) == (
        False,
        False,
        False,
    )
    # The vasprun.xml flags of the summary are reported as before, separately.
    assert (result["electronic_convergence"], result["ionic_convergence"]) == (True, True)


def test_paired_outputs_agree_with_vasprun_flags(tmp_path):
    """On the complete paired outputs, VASP's OUTCAR statements and pymatgen's vasprun flags agree."""

    for case in ACCEPTANCE_CASES:
        result = _parse(case, tmp_path)
        evidence = result["diagnostics"]["outcar_evidence"]
        assert evidence["ionic_steps"] == result["ionic_steps"]
        assert evidence["electronic_converged_final_step"] is result["electronic_convergence"]
        if evidence["ionic_relaxation"]:
            assert evidence["ionic_converged"] is result["ionic_convergence"]
        assert result["diagnostics"]["outcar_parsed"] is True and result["diagnostics"]["outcar_error"] == ""


def _rendered_evidence_rows(evidence) -> dict[str, str]:
    import re

    from test_methods import _render

    page = _render({"diagnostics": {"outcar_parsed": evidence["readable"], "outcar_error": evidence["error"],
                                    "outcar_evidence": evidence, "parser": "pymatgen-remote"}})
    rows = re.findall(r'<tr data-outcar-evidence="(\w+)">\s*<td>([^<]*)</td>\s*<td>(.*?)</td>', page, re.S)
    for _name, label, _value in rows:
        assert label.endswith(", as reported by VASP (OUTCAR)"), label
    if rows:
        note = " ".join(page[page.index("<tr data-outcar-evidence-note>"):].split("</tr>", 1)[0].split())
        assert "repeat what VASP reported in OUTCAR" in note
        assert "not an independent validation and are not used to accept these results" in note
    else:
        assert "data-outcar-evidence-note" not in page
    return {name: " ".join(value.split()) for name, _label, value in rows}


def test_results_page_labels_the_outcar_evidence(tmp_path):
    relax = outcar_termination_evidence(str(FIXTURES / "relax_v5.OUTCAR.gz"), parameters=RELAX)
    assert _rendered_evidence_rows(relax) == {"normal_termination": "Yes", "electronic": "Yes", "ionic": "Yes"}

    stopped = outcar_termination_evidence(str(FIXTURES / "stopped_v5.OUTCAR.xz"), parameters=RELAX)
    assert _rendered_evidence_rows(stopped) == {"normal_termination": "Yes", "electronic": "Yes", "ionic": "No"}

    static = outcar_termination_evidence(str(FIXTURES / "static_si.OUTCAR.gz"), parameters=STATIC)
    assert _rendered_evidence_rows(static)["ionic"] == "Not applicable (not a relaxation)"

    data = _cut_before_line(_without_ediff_before_step(_raw("relax8_v6.OUTCAR.gz"), 8), REACHED)
    killed = outcar_termination_evidence(_write(tmp_path, "OUTCAR", data), parameters=RELAX)
    assert _rendered_evidence_rows(killed) == {
        "normal_termination": "No",
        "electronic": "No (1 of 8 ionic steps without electronic convergence)",
        "ionic": "No",
    }

    unreadable = outcar_termination_evidence(_write(tmp_path, "empty", b""), parameters=RELAX)
    assert _rendered_evidence_rows(unreadable) == {}


if __name__ == "__main__" and "--record" in sys.argv:
    _record()
