"""Per-candidate DFT-D3 on the last ladder relaxation (INCAR policy v5, lab decision 19 Dec 2026).

A candidate whose bonded connectivity is 0D or 2D runs step 4 with DFT-D3(BJ),
decided by the Relaxed Structure rule; 3D candidates never; steps 1-3 and the
ranking step 5 never; the shared INCARs never carry IVDW. The launch bridge
records each decision with the launch and the step's evidence, and refuses a
step whose candidate cannot be observed. Finalists' final statics strip D3,
which waits on the phase-diagram static recipe (recorded as not implemented).
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

from backend.structure_search import finalists, incar_policy
from backend.structure_search.bridge.launcher import (
    CANDIDATE_INCAR_REFUSED,
    CandidateIncarError,
    complete_candidate_dispersion,
    dispersion_launch_settings,
    run_search,
    treatment_launch_settings,
)
from backend.structure_search.search_plan import build_search_plan_from_formula

BRIDGE_FIXTURES = Path(__file__).parent / "fixtures" / "structure_search_bridge"
GENERATOR = {"name": "bmd-compute", "version": "test", "git_commit": "0" * 40}
TWO_D = "dispersion.two_dimensional_connectivity"
ZERO_D = "dispersion.zero_dimensional_connectivity"
SI_POSCAR = "Si\n1.0\n0 2.7 2.7\n2.7 0 2.7\n2.7 2.7 0\nSi\n2\ndirect\n0 0 0\n0.25 0.25 0.25\n"


def _rule():
    return incar_policy.per_candidate_dispersion_record()


def _fake_check(tmp_path, verdict: dict | None, *, exit_status: int = 0) -> list[str]:
    """A dispersion check that prints ``verdict`` (or nothing) and exits with ``exit_status``."""

    script = tmp_path / "fake_dispersion_check.py"
    script.write_text(textwrap.dedent(f"""
        import json, sys
        verdict = {json.dumps(verdict)!r}
        if verdict != "null":
            print(verdict)
        sys.exit({exit_status})
    """))
    return [sys.executable, str(script)]


def _verdict(dimensionality, status="observed"):
    trigger = {2: TWO_D, 0: ZERO_D}.get(dimensionality) if status == "observed" else None
    return {"status": status, "dimensionality": dimensionality, "method_id": "pymatgen.crystalnn_larsen_dimensionality",
            "pymatgen_version": "test", "trigger": trigger}


def _calcfold(tmp_path, incar="ISPIN = 1\nNSW = 300\n") -> Path:
    fold = tmp_path / "CalcFold1"
    fold.mkdir(parents=True, exist_ok=True)
    (fold / "INCAR").write_text(incar)
    (fold / "POSCAR").write_text(SI_POSCAR)
    return fold


# -- plan rule -------------------------------------------------------------------------


def test_the_plan_records_the_rule_and_the_shared_incars_never_carry_ivdw():
    for formula in ("Si", "Au", "MnSi"):
        plan = build_search_plan_from_formula(formula, generator=GENERATOR)
        rule = plan.record["screening_and_ranking"]["per_candidate_dispersion"]
        assert rule["step"] == incar_policy.DISPERSION_STEP == 4
        assert rule["method"] == "dftd3-bj" and rule["incar_effect"] == {"IVDW": 12}
        assert rule["trigger_by_dimensionality"] == {"0": ZERO_D, "2": TWO_D}
        assert rule["never_on_steps"] == [1, 2, 3, 5]
        assert plan.record["screening_and_ranking"]["policy_version"] == 5
        for entry in plan.record["incar_files"].values():
            assert "IVDW" not in entry["text"]
        assert dispersion_launch_settings(plan.record["screening_and_ranking"]) == {"dispersion": rule}
    assert "IVDW" in incar_policy.FORBIDDEN_KEYS


def test_older_plans_without_the_rule_launch_without_it():
    assert dispersion_launch_settings({"steps": []}) == {"dispersion": None}


# -- the launcher's decision -----------------------------------------------------------


@pytest.mark.parametrize("dimensionality, applied", [(0, True), (2, True), (3, False), (1, False)])
def test_0d_and_2d_candidates_get_ivdw_and_others_do_not(tmp_path, dimensionality, applied):
    fold = _calcfold(tmp_path)
    decision = complete_candidate_dispersion(fold, _rule(), command=_fake_check(tmp_path, _verdict(dimensionality)))
    incar = (fold / "INCAR").read_text()
    assert decision["applied"] is applied
    assert ("IVDW = 12" in incar) is applied
    assert decision["incar_effect"] == ({"IVDW": 12} if applied else {})
    assert decision["trigger"] == ({0: ZERO_D, 2: TWO_D}[dimensionality] if applied else "none")
    assert decision["observation"]["dimensionality"] == dimensionality


@pytest.mark.parametrize("verdict, exit_status, message", [
    (_verdict(None, status="analysis_failed"), 0, "could not be observed"),
    ({"status": "unreadable_structure"}, 0, "could not be observed"),
    (None, 0, "check failed"),
    (_verdict(3), 1, "check failed"),
    ({**_verdict(3), "trigger": TWO_D}, 0, "is not the plan's"),
])
def test_a_candidate_that_cannot_be_decided_is_refused(tmp_path, verdict, exit_status, message):
    fold = _calcfold(tmp_path)
    with pytest.raises(CandidateIncarError, match=message):
        complete_candidate_dispersion(fold, _rule(), command=_fake_check(tmp_path, verdict, exit_status=exit_status))
    assert "IVDW" not in (fold / "INCAR").read_text()


def test_an_incar_that_already_sets_ivdw_is_refused(tmp_path):
    fold = _calcfold(tmp_path, incar="ISPIN = 1\nIVDW = 11\n")
    with pytest.raises(CandidateIncarError, match="already sets IVDW"):
        complete_candidate_dispersion(fold, _rule(), command=_fake_check(tmp_path, _verdict(2)))


def test_the_real_check_agrees_with_the_relaxed_structure_resolver(tmp_path):
    """Guard (g): for the same structure, the search's verdict is what an ordinary PBE relaxation decides."""

    from pymatgen.core import Lattice, Structure

    from backend.calculations.default_treatments import resolve_default_treatments
    from backend.calculations.registry import desired_output_workflow_spec
    from backend.structure_search.bridge.dispersion_check import candidate_verdict

    graphite = Structure(Lattice.hexagonal(2.46, 6.7), ["C"] * 4,
                         [[0, 0, 0.25], [0, 0, 0.75], [1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]])
    silicon = Structure(Lattice.cubic(5.43), ["Si"] * 8,
                        [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5],
                         [0.25, 0.25, 0.25], [0.75, 0.75, 0.25], [0.75, 0.25, 0.75], [0.25, 0.75, 0.75]])
    n2_crystal = Structure(Lattice.cubic(6.0), ["N", "N"], [[0, 0, 0], [0.183, 0, 0]])
    for structure in (graphite, silicon, n2_crystal):
        verdict = candidate_verdict(structure)
        # BMD standard 3: Relaxed Structure is now r2SCAN and never takes D3; the search's
        # step 4 still mirrors BMD's PBE relaxation, whose D3 decision the Electronic DOS's
        # two PBE relaxations carry (v1.11.0: relaxed_structure, then PBE).
        resolved = resolve_default_treatments(structure, desired_output_workflow_spec("electronic_dos"))
        applied = {t.consideration_id for t in resolved.applied_treatments} & {TWO_D, ZERO_D}
        assert verdict["status"] == "observed"
        assert ({verdict["trigger"]} - {None}) == applied
        rule = _rule()
        assert rule["trigger_by_dimensionality"].get(str(verdict["dimensionality"])) == verdict["trigger"]


# -- through the real bridge with fake VASP (Linux) ---------------------------------------


def _rig(tmp_path):
    from test_structure_search_bridge_end_to_end_fake import Rig

    return Rig(tmp_path)


def _run(rig, specific, *, steps=5, **settings):
    from test_structure_search_bridge_end_to_end_fake import BRIDGE

    status = run_search(
        [sys.executable, str(BRIDGE_FIXTURES / "fake_uspex.py"), "--search-dir", str(rig.search),
         "--bridge", BRIDGE, "--structures", "2", "--steps", str(steps), "--parallel", "2",
         "--specific", str(specific)],
        rig.bridge_environment(), rig.search, rig.settings(max_parallel=2, **settings),
        master_log=rig.root / "master.log",
    )
    assert status == 0, (rig.root / "master.log").read_text()
    return json.loads((rig.search / "fake_uspex_results.json").read_text())


def _specific(tmp_path, plan) -> Path:
    specific = tmp_path / "Specific"
    specific.mkdir()
    for name, entry in plan.record["incar_files"].items():
        (specific / name).write_text(entry["text"])
    return specific


@pytest.mark.parametrize("dimensionality", [2, 3])
def test_only_step_4_of_a_layered_candidate_runs_dft_d3(tmp_path, dimensionality):
    """Guards (a) and (e): IVDW on step 4 only, and only for 0D/2D; launch and evidence records carry the
    decision, and the archived INCAR is the one VASP ran."""

    plan = build_search_plan_from_formula("Si", generator=GENERATOR)
    screening = plan.record["screening_and_ranking"]
    launch = {**treatment_launch_settings(screening.get("bmd_treatments")), **dispersion_launch_settings(screening),
              "dispersion_check_command": _fake_check(tmp_path, _verdict(dimensionality))}
    rig = _rig(tmp_path / "rig")
    results = _run(rig, _specific(tmp_path, plan), **launch)
    applied = dimensionality == 2
    for name, result in results.items():
        assert result["exit_codes"] == [0] * 5
        launches = [json.loads(line) for line in (rig.search / name / "bmd_launch.jsonl").read_text().splitlines()]
        for record in launches:
            if record["step"] == 4:
                assert record["dispersion_decision"]["applied"] is applied
                assert record.get("incar_appended") == ("IVDW = 12" if applied else None)
            else:
                assert "dispersion_decision" not in record and record.get("incar_appended") is None
    for run in rig.srun_records():
        assert ("IVDW = 12" in run["incar"]) is (applied and run["key"].endswith(":4"))
    records = [json.loads(path.read_text()) for path in (rig.search / "bmd_evidence" / "steps").glob("*/record.json")]
    for record in records:
        archived = (rig.search / "bmd_evidence" / "steps" / record["id"] / "INCAR").read_text()
        if record["step"] == 4:
            assert record["launch"]["dispersion_decision"]["applied"] is applied
            assert ("IVDW = 12" in archived) is applied
        else:
            assert "dispersion_decision" not in record["launch"] and "IVDW" not in archived


def test_a_candidate_whose_dimensionality_fails_is_refused_without_starting_vasp(tmp_path):
    """Guard (c): analysis_failed -> status 126 and no VASP."""

    plan = build_search_plan_from_formula("Si", generator=GENERATOR)
    screening = plan.record["screening_and_ranking"]
    rig = _rig(tmp_path / "rig")
    results = _run(rig, _specific(tmp_path, plan), **dispersion_launch_settings(screening),
                   dispersion_check_command=_fake_check(tmp_path, _verdict(None, status="analysis_failed")))
    for result in results.values():
        assert result["exit_codes"][:4] == [0, 0, 0, CANDIDATE_INCAR_REFUSED]
    assert not any(run["key"].endswith(":4") for run in rig.srun_records())


# -- finalists ---------------------------------------------------------------------------


def test_the_finalist_record_states_the_d3_rule_and_that_stripping_is_pending():
    record = finalists.final_evaluation_record()
    assert "0D or 2D" in record["geometry_dispersion"]
    assert record["final_static_dispersion"]["status"] == "applied"
    assert "phase_diagram_static" in record["final_static_dispersion"]["recipe"]


def test_the_origin_says_how_the_geometry_was_relaxed():
    from pymatgen.core import Lattice, Structure

    structure = Structure(Lattice.cubic(4.08), ["Au"] * 4, [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    with_d3 = finalists.final_evaluation_request(structure, plan_digest="sha256:" + "0" * 64, individual_id=3,
                                                 step4_dispersion={"applied": True, "trigger": TWO_D})
    without = finalists.final_evaluation_request(structure, plan_digest="sha256:" + "0" * 64, individual_id=3,
                                                 step4_dispersion={"applied": False, "trigger": "none"})
    unknown = finalists.final_evaluation_request(structure, plan_digest="sha256:" + "0" * 64, individual_id=3)
    assert with_d3["origin"]["geometry"] == "PBE-D3-relaxed (0D/2D)"
    assert without["origin"]["geometry"] == "PBE-relaxed"
    assert "step4_dispersion" not in unknown["origin"]
    assert with_d3["request"] == without["request"] == unknown["request"]
