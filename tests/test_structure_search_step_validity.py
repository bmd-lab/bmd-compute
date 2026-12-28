"""Post-step validity check for USPEX search steps (USPEX integration step 2).

Step validity policy 2 (item 4, Lee Burton, 28 Dec 2026): VASP's exit status, a readable
vasprun.xml and the 6 Nov rules only. History: up to v1.11.0 (feb3628) this file also had
test_empty_and_oversized_files_are_invalid_evidence (empty OUTCAR; files over
MAX_EVIDENCE_BYTES), test_contcar_atom_count_must_match, the missing_outcar, no_toten,
mismatch, missing_contcar and bad_contcar cases of
test_missing_or_malformed_evidence_is_invalid, test_step_without_a_policy_fails_closed and
test_checker_errors_fail_closed (both invalid_evidence). Those rules are gone; the tests below
show such steps now count.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from backend.structure_search import incar_policy, step_validity
from backend.structure_search.step_validity import (
    EXECUTION_FAILED,
    INVALID_CONVERGENCE,
    INVALID_EVIDENCE,
    NOT_ASSESSED,
    VALID,
    evaluate_step,
    withhold_outputs,
)

REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "fake_vasp_outputs", REPO / "tests" / "fixtures" / "structure_search_bridge" / "fake_vasp_outputs.py"
)
fake = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fake)


def _calcfold(tmp_path, step, variant="valid"):
    folder = tmp_path / f"CalcFold_{step}_{variant}"
    folder.mkdir()
    (folder / "POSCAR").write_text("Si\n1.0\n3 0 0\n0 3 0\n0 0 3\nSi\n1\nDirect\n0 0 0\n")
    (folder / "INCAR").write_text(f"STEP = {step}\n")
    fake.write_outputs(folder, step, -10.0 * step, variant)
    return folder


def _evaluate(tmp_path, step, variant="valid", returncode=0, **kwargs):
    return evaluate_step(step, _calcfold(tmp_path, step, variant), returncode=returncode, **kwargs)


@pytest.mark.parametrize("step", [1, 2, 3, 4, 5])
def test_converged_steps_are_valid(tmp_path, step):
    result = _evaluate(tmp_path, step)
    assert result["classification"] == VALID, result
    assert result["reasons"] == []
    assert result["evidence"]["converged_electronic"] is True
    assert result["evidence"]["free_energy_ev"] == pytest.approx(-10.0 * step)


@pytest.mark.parametrize("step", [1, 2, 3, 4, 5])
def test_nelm_exhaustion_is_invalid_in_every_step(tmp_path, step):
    result = _evaluate(tmp_path, step, "nelm")
    assert result["classification"] == INVALID_CONVERGENCE
    assert "electronic loop not converged" in result["reasons"][0]


@pytest.mark.parametrize("step", [1, 2, 3])
def test_reaching_nsw_is_allowed_in_steps_1_to_3(tmp_path, step):
    result = _evaluate(tmp_path, step, "nsw")
    assert result["evidence"]["converged_ionic"] is False
    assert result["classification"] == VALID


def test_reaching_nsw_is_invalid_in_step_4(tmp_path):
    result = _evaluate(tmp_path, 4, "nsw")
    assert result["classification"] == INVALID_CONVERGENCE
    assert result["reasons"] == ["ionic relaxation not converged: 99 ionic steps reached NSW = 99"]


@pytest.mark.parametrize("step", [1, 4, 5])
def test_non_finite_energy_is_invalid(tmp_path, step):
    result = _evaluate(tmp_path, step, "nan")
    assert result["classification"] == INVALID_CONVERGENCE
    assert result["reasons"] == ["the final energy is not finite"]


@pytest.mark.parametrize(
    ("variant", "fragment"),
    [
        ("missing_vasprun", "vasprun.xml is missing"),
        ("truncated", "vasprun.xml cannot be read"),
    ],
)
def test_a_missing_or_unreadable_vasprun_is_invalid_evidence(tmp_path, variant, fragment):
    # v1.11.0 (feb3628): test_missing_or_malformed_evidence_is_invalid, with the OUTCAR and CONTCAR
    # cases and no_energy (then invalid evidence) as well.
    for step in (1, 5):
        result = evaluate_step(step, _calcfold_in(tmp_path, step, variant), returncode=0)
        assert result["classification"] == INVALID_EVIDENCE, result
        assert fragment in result["reasons"][0]


def test_an_empty_vasprun_is_invalid_evidence(tmp_path):
    folder = _calcfold(tmp_path, 4)
    (folder / "vasprun.xml").write_text("")
    result = evaluate_step(4, folder, returncode=0)
    assert result["classification"] == INVALID_EVIDENCE and result["reasons"] == ["vasprun.xml is empty"]


def test_a_missing_final_energy_fails_the_energy_rule(tmp_path):
    # The 6 Nov rule's valid energy (v1.11.0: invalid evidence).
    for step in (1, 5):
        result = evaluate_step(step, _calcfold_in(tmp_path, step, "no_energy"), returncode=0)
        assert result["classification"] == INVALID_CONVERGENCE, result
        assert result["reasons"] == ["vasprun.xml has no final free energy"]


@pytest.mark.parametrize("variant", ["missing_outcar", "no_toten", "mismatch", "missing_contcar", "bad_contcar"])
def test_outcar_and_contcar_are_not_bmds_to_judge(tmp_path, variant):
    # Q4: USPEX reads them, and what it cannot read is its verdict (v1.11.0: invalid evidence).
    for step in (1, 5):
        result = evaluate_step(step, _calcfold_in(tmp_path, step, variant), returncode=0)
        assert result["classification"] == VALID, result


def test_an_outcar_energy_differing_from_vasprun_now_counts(tmp_path):
    folder = _calcfold(tmp_path, 5, "mismatch")
    result = evaluate_step(5, folder, returncode=0)
    assert result["classification"] == VALID and step_validity.counts(result["classification"])
    assert result["evidence"]["free_energy_ev"] == pytest.approx(-50.0)


def _calcfold_in(tmp_path, step, variant):
    base = tmp_path / f"s{step}"
    base.mkdir(exist_ok=True)
    return _calcfold(base, step, variant)


def test_no_size_limit_and_no_contcar_atom_count(tmp_path):
    assert not hasattr(step_validity, "MAX_EVIDENCE_BYTES") and not hasattr(step_validity, "ENERGY_AGREEMENT_EV")
    folder = _calcfold(tmp_path, 2)
    (folder / "CONTCAR").write_text("Si2\n1.0\n3 0 0\n0 3 0\n0 0 3\nSi\n2\nDirect\n0 0 0\n0.5 0.5 0.5\n")
    (folder / "OUTCAR").write_text("")
    assert evaluate_step(2, folder, returncode=0)["classification"] == VALID


def _strip(folder: Path, pattern: str) -> None:
    path = folder / "vasprun.xml"
    path.write_text(re.sub(pattern, "", path.read_text(), flags=re.S))


@pytest.mark.parametrize(("pattern", "error"), [
    (r"  <calculation>.*?</calculation>\n", "IndexError"),
    (r'\s*<i type="int" name="NELM">[^<]*</i>', "KeyError: 'NELM'"),
])
def test_vaspruns_pymatgen_cannot_read_are_invalid_evidence(tmp_path, pattern, error):
    # Item 9 proposed "not finished" for a vasprun.xml with no ionic step and "not assessed" for
    # one without NELM/NSW. pymatgen 2026.7.16 cannot read either file at all, so both are an
    # unreadable vasprun.xml, as in v1.11.0 (feb3628), with pymatgen's own error as the reason.
    folder = _calcfold(tmp_path, 3)
    _strip(folder, pattern)
    result = evaluate_step(3, folder, returncode=0)
    assert result["classification"] == INVALID_EVIDENCE, result
    assert result["reasons"][0].startswith("vasprun.xml cannot be read: " + error)


@pytest.mark.parametrize("returncode", [1, 7, 137, None])
def test_nonzero_exit_is_execution_failure_whatever_the_files_say(tmp_path, returncode):
    result = _evaluate(tmp_path, 4, "valid", returncode=returncode)
    assert result["classification"] == EXECUTION_FAILED
    assert result["evidence"] is None


def test_stopped_step_is_execution_failure(tmp_path):
    result = _evaluate(tmp_path, 2, "valid", returncode=0, stopped=True)
    assert result["classification"] == EXECUTION_FAILED
    assert result["reasons"] == ["the launcher stopped the step"]


def test_a_step_without_a_rule_is_not_assessed(tmp_path):
    # v1.11.0 (feb3628): test_step_without_a_policy_fails_closed (invalid evidence).
    folder = _calcfold(tmp_path, 1)
    result = evaluate_step(6, folder, returncode=0)
    assert result["classification"] == NOT_ASSESSED
    assert result["not_assessed"] == ["no validity rule for step 6"]
    assert result["convergence_assessment"] == {"status": "not_assessed", "defect": True,
                                                "reason": "no validity rule for step 6"}


def test_a_failure_of_the_check_itself_is_not_assessed_logged_as_a_defect(tmp_path, monkeypatch, caplog):
    # Q6 (Lee Burton, 28 Dec 2026), with the supervisor's conditions: a BMD defect, logged at
    # ERROR and marked in the record. v1.11.0 (feb3628): test_checker_errors_fail_closed.
    folder = _calcfold(tmp_path, 4)

    def broken(_):
        raise RuntimeError("boom")

    monkeypatch.setattr(step_validity, "read_evidence", broken)
    with caplog.at_level("ERROR", logger="backend.structure_search.step_validity"):
        result = evaluate_step(4, folder, returncode=0)
    assert result["classification"] == NOT_ASSESSED and step_validity.counts(NOT_ASSESSED)
    assert "RuntimeError: boom" in result["not_assessed"][0]
    assert result["convergence_assessment"]["defect"] is True
    assert any("not assessed (BMD defect)" in record.getMessage() and "boom" in record.getMessage()
               for record in caplog.records)


def test_evaluation_is_deterministic_and_does_not_modify_files(tmp_path):
    folder = _calcfold(tmp_path, 4, "nsw")
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    first = evaluate_step(4, folder, returncode=0)
    second = evaluate_step(4, folder, returncode=0)
    assert first == second
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before


def test_withhold_preserves_every_file_and_hides_what_uspex_reads(tmp_path):
    folder = _calcfold(tmp_path, 4, "nsw")
    originals = {path.name: path.read_bytes() for path in folder.iterdir()}
    archive = tmp_path / "archive"
    files = withhold_outputs(folder, archive, "req-1")
    names = {entry["name"] for entry in files}
    assert names == {"OUTCAR", "OSZICAR", "CONTCAR", "vasprun.xml", "INCAR", "POSCAR"}
    for entry in files:
        name = entry["name"]
        assert (archive / name).read_bytes() == originals[name]
        assert entry["sha256"] == hashlib.sha256(originals[name]).hexdigest()
        if name in step_validity.USPEX_READ_FILES:
            assert not (folder / name).exists()
            assert (folder / entry["withheld_as"]).read_bytes() == originals[name]
        else:
            assert (folder / name).read_bytes() == originals[name]


def test_policy_matches_the_lab_decision_and_incar_policy():
    assert incar_policy.STEP_VALIDITY is step_validity.STEP_VALIDITY
    rows = {row["step"]: row for row in step_validity.STEP_VALIDITY}
    assert [rows[s]["ionic_convergence"] for s in (1, 2, 3, 4, 5)] == [False, False, False, True, False]
    assert all(rows[s]["electronic_convergence"] and rows[s]["valid_energy"] for s in rows)
    assert len(rows) == incar_policy.NUM_STEPS
    assert step_validity.STEP_VALIDITY_POLICY_VERSION == 2  # v1.11.0 (feb3628): 1
    decision = [row for row in incar_policy.LAB_DECISIONS if row["date"] == "2026-12-28"]
    assert len(decision) == 1 and "readable vasprun.xml" in decision[0]["rule"]


def test_bridge_documents_the_validity_exit_codes():
    from backend.structure_search.bridge import protocol

    text = (REPO / "backend" / "structure_search" / "bridge" / "bmd_bridge.sh").read_text()
    assert f"#   {protocol.EXIT_INVALID_CONVERGENCE}    VASP exited with status 0" in text
    assert f"#   {protocol.EXIT_INVALID_EVIDENCE}    VASP exited with status 0" in text
    reserved = {120, 121, 122, 123, 124, 127, 143}
    assert {protocol.EXIT_INVALID_CONVERGENCE, protocol.EXIT_INVALID_EVIDENCE}.isdisjoint(reserved)


def test_ordinary_workflows_never_use_the_search_validity_check():
    """The check is isolated to structure-search execution."""

    users = []
    for path in sorted((REPO / "backend").rglob("*.py")) + [REPO / "main.py"]:
        if "structure_search" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        if re.search(r"step_validity", text):
            users.append(str(path.relative_to(REPO)))
    assert users == []
    for path in sorted((REPO / "compute_api").rglob("*.py")):
        assert "step_validity" not in path.read_text(encoding="utf-8")


REAL_VASPRUNS = sorted((REPO / "tests" / "fixtures" / "vasp_outcar_evidence").glob("*vasprun.xml.gz"))


@pytest.mark.parametrize("fixture", REAL_VASPRUNS, ids=[path.name for path in REAL_VASPRUNS])
def test_a_real_vasprun_without_nelm_and_nsw_in_its_incar_is_still_assessed(tmp_path, fixture):
    # VASP writes its whole parameter list, defaults included, into <parameters>, so a run
    # with VASP's default NELM/NSW (none in the INCAR) is still assessed from there; it is
    # never "not assessed" (supervisor, 28 Dec 2026). The closest test without a new VASP run:
    # the real fixtures with NELM and NSW deleted from their <incar> block.
    import gzip

    from pymatgen.io.vasp import Vasprun

    text = gzip.decompress(fixture.read_bytes()).decode("utf-8")
    head, incar_block, tail = re.split(r"(<incar>.*?</incar>)", text, maxsplit=1, flags=re.S)
    incar_block = re.sub(r'\s*<i[^>]*name="(NELM|NSW)"[^>]*>[^<]*</i>', "", incar_block)
    assert 'name="NELM"' not in incar_block and 'name="NSW"' not in incar_block
    folder = tmp_path / "CalcFold1"
    folder.mkdir()
    (folder / "vasprun.xml").write_text(head + incar_block + tail, encoding="utf-8")
    vasprun = Vasprun(str(folder / "vasprun.xml"), parse_dos=False, parse_eigen=False, parse_potcar_file=False)
    assert "NELM" in vasprun.parameters and "NSW" in vasprun.parameters
    for step in (3, 4, 5):
        result = evaluate_step(step, folder, returncode=0)
        assert result["classification"] in (VALID, INVALID_CONVERGENCE), result
