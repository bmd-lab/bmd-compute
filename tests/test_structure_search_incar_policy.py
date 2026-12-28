"""Structure-search INCAR ladder (#65; BMD lab decision of 5 Nov 2026; INCAR policy 6, 27 Dec 2026).

History: up to v1.11.0 (feb3628, INCAR policy 5) this file pinned the PBE
ladder: USPEX manual INCAR_1-3, BMD's Geometry Optimisation pass 1 on step 4
and BMD's Static Energy on step 5, with KresolStart limits on steps 4-5.
INCAR policy 6 (USPEX PR D) replaces steps 3-5 with the MP24 r2SCAN
standard's jobs and the KresolStart limits with per-candidate KSPACING; the
tests of the policy-5 steps were replaced by the tests of their policy-6
counterparts below, and the golden INCARs re-pinned.
"""

from pathlib import Path

import pytest
from conftest import synthetic_enmax_metadata, use_enmax_metadata

from backend.calculations import r2scan_standard
from backend.calculations.geometry_relaxation import POTCAR_RECORD_SCHEMA, resolve_potcar_record
from backend.calculations.models import Modifier
from backend.calculations.resources import DEFAULT_NCORE
from backend.structure_search import incar_policy
from backend.structure_search.incar_policy import (
    NUM_STEPS,
    IncarPolicyError,
    incar_ladder,
    incar_policy_record,
    incar_texts,
    ladder_cutoffs,
    render_incar,
    require_spec_matches_ladder,
    search_cutoff_record,
    write_incar_files,
)
from backend.structure_search.spec import StructureSearchSpec


FIXTURES = Path(__file__).parent / "fixtures" / "structure_search"

# Tests never read the production ENMAX metadata (tests/conftest.py). These
# SYNTHETIC test metadata carry the published PBE_64 values for the symbols
# the golden searches use (Si 245.345, Li_sv 499.034, O 400.0 eV).
SEARCH_ENMAX = {"Si": 245.345, "Li_sv": 499.034, "O": 400.0, "He": 478.896}

# Golden searches: (fixture folder, elements, early ENCUT). Steps 3-5 use MP24's 680 eV.
GOLDEN_SEARCHES = [
    ("incar_Si", ["Si"], 250),
    ("incar_Li2O", ["Li", "O"], 500),
]

KPAR = {1: 1, 2: 1, 3: 1, 4: 4, 5: 4}  # lab decision, 5 Nov 2026


def _wide(step):
    return {"ISPIN": 2, "NCORE": 4, "KPAR": KPAR[step], "LWAVE": False, "LCHARG": False}


@pytest.fixture(autouse=True)
def search_enmax_metadata(monkeypatch, tmp_path):
    use_enmax_metadata(monkeypatch, tmp_path / "enmax.json", synthetic_enmax_metadata(SEARCH_ENMAX))


@pytest.fixture
def si_record():
    return search_cutoff_record(["Si"])


def _settings(record, step):
    return incar_ladder(record)[step - 1].settings


@pytest.mark.parametrize(("folder", "elements", "early"), GOLDEN_SEARCHES)
@pytest.mark.parametrize("step", range(1, NUM_STEPS + 1))
def test_incar_matches_golden_file(folder, elements, early, step):
    text = incar_texts(search_cutoff_record(elements))[f"INCAR_{step}"]
    assert text == (FIXTURES / folder / f"INCAR_{step}").read_text(encoding="utf-8")


@pytest.mark.parametrize(("folder", "elements", "early"), GOLDEN_SEARCHES)
def test_cutoffs_follow_bmd_rules(folder, elements, early):
    # Policy 6: steps 1-2 at the early cutoff on the MP24 POTCARs' ENMAX,
    # steps 3-5 at MP24's fixed ENCUT (was: BMD's relaxation and static cutoffs).
    record = search_cutoff_record(elements)
    assert ladder_cutoffs(record) == {"early": early, "mp24": 680}
    assert r2scan_standard.ENCUT_EV == 680
    encuts = [_settings(record, n)["ENCUT"] for n in range(1, 6)]
    assert encuts == [early, early, 680, 680, 680]
    # History: up to v1.11.0 (feb3628) the record was BMD's plane_wave_cutoff/1
    # rule record; it is now the POTCAR identity record (common settings, 28 Dec 2026).
    assert record["schema"] == POTCAR_RECORD_SCHEMA == "bmd_compute.potcar_identity"
    assert early >= record["max_enmax_ev"]


def test_search_record_uses_mp24_potcar_symbols_and_metadata():
    # Policy 6: MP24's POTCAR symbols and the MP24 metadata file (was: BMD's generator symbols).
    record = search_cutoff_record(["Li", "O"])
    assert record == resolve_potcar_record(["Li_sv", "O"], functional="PBE_64", symbol_set="mp24")
    assert record["metadata"]["symbol_set"] == "mp24"
    assert record["max_enmax_ev"] == 499.034


def test_early_cutoff_rounds_up_to_50_ev():
    assert incar_policy.EARLY_STEP_ENCUT_MULTIPLIER == 1.0
    assert incar_policy.early_step_encut(245.345) == 250
    assert incar_policy.early_step_encut(400.0) == 400
    assert incar_policy.early_step_encut(400.001) == 450
    assert incar_policy.early_step_encut(499.034) == 500


# --- Steps 1-2: the USPEX manual's example INCARs in PBEsol (Q-D1) ------------

MANUAL = [
    {"PREC": "Low", "EDIFF": 1e-2, "EDIFFG": 1e-1, "NSW": 65, "IBRION": 2, "POTIM": 0.02,
     "ISIF": 4, "ISMEAR": 1, "SIGMA": 0.10, "GGA": "PS"},
    {"PREC": "Normal", "EDIFF": 1e-3, "EDIFFG": 1e-2, "NSW": 55, "IBRION": 1, "POTIM": 0.30,
     "ISIF": 4, "ISMEAR": 1, "SIGMA": 0.08, "GGA": "PS"},
]


@pytest.mark.parametrize("step", [1, 2])
def test_manual_steps_set_only_the_manual_tags_and_search_wide_tags(si_record, step):
    # Policy 6: steps 1-2 only (step 3 is MP24's pre-relaxation), PBEsol, ISPIN 2.
    settings = dict(_settings(si_record, step))
    assert settings.pop("ENCUT") == 250
    assert settings == {**MANUAL[step - 1], **_wide(step)}
    for key in ("ALGO", "LREAL", "LASPH", "NELM", "ADDGRID", "METAGGA"):
        assert key not in settings


# --- Steps 3-5: the MP24 jobs' own INCARs ---------------------------------------

def _mp24_incar(job):
    import warnings

    from backend.structure_search.incar_policy import _placeholder_structure

    stage = r2scan_standard.standard_stage(job, {Modifier.SPIN_POLARIZED})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        incar = r2scan_standard.input_set_generator(stage, ncore=DEFAULT_NCORE).get_input_set(
            _placeholder_structure(("Si",), (1,)), potcar_spec=True).incar
    return {key: incar_policy._plain(value) for key, value in dict(incar).items()}


@pytest.mark.parametrize(("step", "job"), [(3, "pre_relax"), (4, "relax"), (5, "static")])
def test_mp24_steps_are_the_r2scan_standard_jobs(si_record, step, job):
    settings = dict(_settings(si_record, step))
    own = _mp24_incar(job)
    assert own.pop("MAGMOM") and own.pop("KSPACING")   # written per candidate
    dropped = incar_policy.OUTPUT_ONLY_STATIC_KEYS if step == 5 else frozenset()
    expected = {key: value for key, value in own.items() if key not in dropped}
    expected.update(_wide(step))
    assert settings == expected
    assert settings["ENCUT"] == 680
    assert incar_policy.MP24_STEP_JOBS[step] == job
    row = incar_policy_record(si_record)["mp24_steps"][step - 3]
    assert row["maker"] == r2scan_standard.ATOMATE2_MAKERS[job]


def test_step_3_is_pbesol_and_steps_4_5_are_r2scan(si_record):
    assert _settings(si_record, 3)["GGA"] == "Ps" and "METAGGA" not in _settings(si_record, 3)
    for step in (4, 5):
        assert _settings(si_record, step)["METAGGA"] == "R2scan"


def test_ladder_is_labelled_search_grade_screening_not_bmd_relaxation(si_record):
    record = incar_policy_record(si_record)
    assert record["energy_grade"] == "search-grade"
    assert record["equivalent_to_bmd_adaptive_relaxation"] is False
    roles = [row["role"] for row in record["steps"]]
    assert roles == ["screening relaxation"] * 4 + ["search ranking single point"]
    sources = [row["source"] for row in record["steps"]]
    assert "PBEsol" in sources[0] and "PBEsol" in sources[1]
    assert "MP24PreRelaxMaker" in sources[2] and "MP24RelaxMaker" in sources[3]
    assert "MP24StaticMaker" in sources[4] and "ranking" in sources[4]
    assert record["treatments"]["dft_u"] is False and record["treatments"]["dispersion"] is False


def test_step_validity_follows_the_lab_decision(si_record):
    validity = {row["step"]: row for row in incar_policy.STEP_VALIDITY}
    assert set(validity) == {1, 2, 3, 4, 5}
    for step in (1, 2, 3):
        assert validity[step]["electronic_convergence"] is True
        assert validity[step]["ionic_convergence"] is False  # reaching NSW is allowed
    assert validity[4]["electronic_convergence"] and validity[4]["ionic_convergence"]
    assert validity[5]["electronic_convergence"] and validity[5]["valid_energy"]
    record = incar_policy_record(si_record)["step_validity"]
    assert record["criteria"] == [dict(row) for row in incar_policy.STEP_VALIDITY]
    # Enforced by the launch bridge; USPEX's handling of a failure was verified on POWER.
    assert record["enforced"] is True
    assert "launch bridge" in record["enforced_by"]
    verified = record["verified_on_power"]
    assert verified["slurm_job"] == "23406856" and verified["uspex_version"] == "25.0"
    assert "not_yet_verified_on_power" not in record


# --- Step 5: ranking single point (Q-D3) ---------------------------------------

def test_step_5_drops_the_output_only_flags_and_keeps_the_tetrahedron_method(si_record):
    settings = _settings(si_record, 5)
    assert (settings["NSW"], settings["ISMEAR"]) == (0, incar_policy.RANKING_ISMEAR) == (0, -5)
    for key in incar_policy.OUTPUT_ONLY_STATIC_KEYS:
        assert key not in settings
    assert settings["KPAR"] == 4     # LELF would force KPAR 1
    dropped = incar_policy_record(si_record)["mp24_steps"][2]["dropped"]
    assert set(dropped) <= incar_policy.OUTPUT_ONLY_STATIC_KEYS and "LELF" in dropped


@pytest.mark.parametrize("formula", ["Al2(SO4)3", "Au", "Mg2SiO4"])
def test_step_5_uses_the_tetrahedron_method_whatever_the_placeholder_mesh(formula):
    from backend.structure_search.search_plan import build_search_plan_from_formula, render_prepared_files

    plan = build_search_plan_from_formula(formula, generator={})
    files = render_prepared_files(plan, bridge_path="/bmd/placeholder/bmd_bridge.sh", generator={})
    lines = files["Specific/INCAR_5"].decode().splitlines()
    assert "ISMEAR = -5" in lines
    assert incar_policy.RANKING_ISMEAR == -5


# --- All steps ----------------------------------------------------------------

def test_search_wide_tags_and_nothing_structure_dependent(si_record):
    for step in incar_ladder(si_record):
        settings = step.settings
        wide = _wide(step.number)
        assert {key: settings[key] for key in wide} == wide
        assert settings["NCORE"] == DEFAULT_NCORE == 4
        assert not incar_policy.FORBIDDEN_KEYS & set(settings)
    for text in incar_texts(si_record).values():
        for key in ("PSTRESS", "MAGMOM", "NBANDS", "KSPACING", "LDAU", "LSORBIT", "IVDW"):
            assert key not in text


def test_ladder_shape():
    assert NUM_STEPS == 5
    assert len(incar_policy.STEP_SOURCES) == 5


def test_render_refuses_forbidden_keys():
    with pytest.raises(ValueError, match="PSTRESS"):
        render_incar({"ENCUT": 580, "PSTRESS": 100})
    with pytest.raises(ValueError, match="NPAR"):
        render_incar({"NCORE": 4, "NPAR": 12})


@pytest.mark.parametrize(
    "record",
    [None, {}, {"rule": {"id": "other", "version": 1}, "ENCUT": 350, "max_enmax_ev": 245.345}],
)
def test_ladder_requires_a_bmd_cutoff_record(record):
    with pytest.raises(IncarPolicyError) as excinfo:
        incar_ladder(record)
    assert excinfo.value.code == incar_policy.INVALID_CUTOFF_RECORD_CODE


def test_record_of_other_potcars_is_refused(si_record):
    # Policy 6: MP24's generator selects the POTCARs; a record naming other
    # symbols no longer matches it (was: a record from other ENMAX metadata,
    # which BMD's pass-1 cutoff depended on; MP24's ENCUT does not).
    other = dict(si_record, potcars=[dict(si_record["potcars"][0], symbol="Si_sv_GW")])
    with pytest.raises(IncarPolicyError) as excinfo:
        incar_ladder(other)
    assert excinfo.value.code == incar_policy.BMD_STAGE_MISMATCH_CODE


def test_record_of_the_pbe_symbol_set_is_refused(si_record):
    old = dict(si_record, metadata=dict(si_record["metadata"], symbol_set=None))
    with pytest.raises(IncarPolicyError) as excinfo:
        incar_ladder(old)
    assert excinfo.value.code == incar_policy.INVALID_CUTOFF_RECORD_CODE


@pytest.mark.parametrize(
    ("kpar", "ncore", "ranks"),
    [(1, 4, 48), (4, 4, 48), (2, 4, 48), (1, 4, 24), (1, 4, 96), (4, 4, 96)],
)
def test_parallel_tags_valid(kpar, ncore, ranks):
    incar_policy.validate_parallel_tags(kpar, ncore, ranks)


@pytest.mark.parametrize(
    ("kpar", "ncore", "ranks", "match"),
    [
        (5, 4, 48, "KPAR = 5 does not divide"),
        (8, 4, 48, "NCORE = 4 does not divide the 6"),
        (1, 4, 6, "NCORE = 4 does not divide the 6"),
        (0, 4, 48, "KPAR must be"),
        (1, 4, True, "ranks must be"),
    ],
)
def test_parallel_tags_invalid(kpar, ncore, ranks, match):
    with pytest.raises(ValueError, match=match):
        incar_policy.validate_parallel_tags(kpar, ncore, ranks)


def test_kpar_by_step_follows_the_lab_decision(si_record):
    assert dict(incar_policy.KPAR_BY_STEP) == KPAR
    assert [_settings(si_record, n)["KPAR"] for n in range(1, 6)] == [1, 1, 1, 4, 4]
    assert incar_policy_record(si_record)["kpar_by_step"] == KPAR


@pytest.mark.parametrize("ranks", [16, 32, 48, 96, 192])
def test_rank_counts_valid_for_every_step(si_record, ranks):
    # KPAR 4 x NCORE 4: ranks must be a multiple of 16. At 48: 12 ranks per group.
    incar_ladder(si_record, ranks=ranks)


@pytest.mark.parametrize(
    ("ranks", "match"),
    [
        (24, "NCORE = 4 does not divide the 6"),   # valid for KPAR 1, not for KPAR 4
        (6, "NCORE = 4 does not divide the 6"),    # invalid already for KPAR 1
        (8, "NCORE = 4 does not divide the 2"),
        (50, "KPAR = 4 does not divide|NCORE"),
    ],
)
def test_rank_counts_invalid_for_some_step_are_refused(si_record, ranks, match):
    with pytest.raises(ValueError, match=match):
        incar_ladder(si_record, ranks=ranks)


def test_ladder_checks_parallel_tags_against_the_rank_count(si_record):
    assert incar_policy.DEFAULT_RANKS_PER_RELAXATION == 48
    assert incar_texts(si_record, ranks=96) == incar_texts(si_record)  # ranks never appear
    assert incar_policy_record(si_record, ranks=96)["ranks_per_relaxation"] == 96


def test_no_lab_decisions_are_open(si_record):
    assert incar_policy.VALUES_NEEDING_LAB_DECISION == {}
    for removed in ("EARLY_STEP_PREC_NEEDS_LAB_DECISION", "STEP_4_CONVERGENCE_NEEDS_LAB_DECISION",
                    "FINAL_SMEARING_NEEDS_LAB_DECISION", "EARLY_STEP_ENCUT_NEEDS_LAB_DECISION",
                    "FIXED_KPAR_NEEDS_LAB_DECISION"):
        assert not hasattr(incar_policy, removed)


def test_policy_record(si_record):
    record = incar_policy_record(si_record)
    assert record["policy_version"] == incar_policy.INCAR_POLICY_VERSION == 6
    # History: the key was "plane_wave_cutoff" up to v1.11.0 (feb3628).
    assert record["potcar_record"] == si_record
    assert "plane_wave_cutoff" not in record
    assert record["cutoffs"] == {"early": 250, "mp24": 680}
    assert record["standard"] == r2scan_standard.protocol_payload()
    decisions = {decision["topic"]: decision for decision in record["lab_decisions"]}
    assert set(decisions) == {
        "INCAR ladder", "KPAR", "Role of the ladder", "Validity of a search step", "KPAR and NCORE",
        "Methodology of searches and of finalist energies",
        "Ranking step and the BMD Static standard", "SOC in the search",
        "Search ladder under the MP24 r2SCAN standard (Q-D1)",
        "Custodian's mesh safeguards in a search (Q-D2)",
        "Output-only flags and KPAR in the ranking step (Q-D3)",
        "Custodian's dentet correction in a search (Q-D4)",
        # Step validity policy 2 (28 Dec 2026; not in v1.11.0, feb3628).
        "What decides a search step's validity (step validity policy 2)",
    }
    for topic in decisions:
        if "(Q-D" in topic:
            assert decisions[topic]["date"] == "2026-12-27"
            assert decisions[topic]["decided_by"] == "Lee Burton"
    for topic in ("Ranking step and the BMD Static standard", "SOC in the search"):
        assert decisions[topic]["date"] == "2026-12-16"
    assert "max_kresol_by_step" not in record   # policy 6: KSPACING per candidate
    assert "origin must not change the methodology" in decisions["Methodology of searches and of finalist energies"]["rule"]
    assert decisions["INCAR ladder"]["date"] == decisions["KPAR"]["date"] == "2026-11-05"
    for topic in ("Role of the ladder", "Validity of a search step", "KPAR and NCORE"):
        assert decisions[topic]["date"] == "2026-11-06"
    assert "must not be described as equivalent" in decisions["Role of the ladder"]["rule"]
    assert decisions["KPAR"]["rule"] == "KPAR = 1 on steps 1-3, KPAR = 4 on steps 4-5."
    assert record["values_needing_lab_decision"] == incar_policy.VALUES_NEEDING_LAB_DECISION
    assert [row["step"] for row in record["steps"]] == [1, 2, 3, 4, 5]


def test_per_candidate_record(si_record):
    per_candidate = incar_policy_record(si_record)["per_candidate"]
    assert per_candidate == incar_policy.per_candidate_record(si_record)
    assert set(per_candidate["start_moments"]) == {"1", "2", "3", "4", "5"}
    assert all(moments == {"Si": 0.6} for moments in per_candidate["start_moments"].values())
    steps = per_candidate["kspacing"]["steps"]
    assert steps["3"]["value"] == incar_policy.KSPACING_FIRST_STEP_VALUE == 0.22
    assert steps["4"]["from_step"] == 3 and steps["5"]["from_step"] == 4
    corrections = per_candidate["corrections"]
    assert corrections["steps"] == [3, 4, 5]
    assert corrections["vasp_errors"] == ["tet", "dentet"]
    assert corrections["handlers"] == list(incar_policy.CORRECTION_HANDLERS)
    assert corrections["max_corrections"] == 5


def _spec(kresol):
    return StructureSearchSpec(
        elements=("Si", "O"), counts=(1, 2), min_atoms=3, max_atoms=12, num_generations=10,
        stop_criterion=5, kresol_start=kresol, walltime="24:00:00",
    )


def test_spec_must_give_one_kresol_per_step():
    # Policy 6: steps 3-5 run KSPACING (USPEX's KPOINTS is set aside), so only
    # the count of KresolStart values is checked (was: limits on steps 4-5).
    require_spec_matches_ladder(_spec((0.12, 0.10, 0.08, 0.04, 0.020)))
    require_spec_matches_ladder(_spec((0.12, 0.10, 0.08, 0.06, 0.04)))
    with pytest.raises(IncarPolicyError) as excinfo:
        require_spec_matches_ladder(_spec((0.12, 0.10, 0.08, 0.04)))
    assert excinfo.value.code == "step_count_mismatch"
    for removed in ("MAX_KRESOL_BY_STEP", "BMD_EQUIVALENT_KRESOL", "BMD_STANDARD_MAX_KRESOL", "bmd_stage_settings"):
        assert not hasattr(incar_policy, removed)


@pytest.mark.parametrize(("folder", "elements", "early"), GOLDEN_SEARCHES)
def test_encut_covers_the_search_potcars(folder, elements, early):
    record = search_cutoff_record(elements)
    incar_policy.require_encut_covers_enmax(record["max_enmax_ev"], record)


def test_enmax_check_is_a_safety_net(si_record, monkeypatch):
    with pytest.raises(IncarPolicyError) as excinfo:
        incar_policy.require_encut_covers_enmax(300.0, si_record)
    error = excinfo.value
    assert error.code == incar_policy.ENCUT_BELOW_ENMAX_CODE == "encut_below_potcar_enmax"
    assert error.diagnostic["steps"] == [1, 2]
    with pytest.raises(IncarPolicyError) as excinfo:
        incar_policy.require_encut_covers_enmax(700.0, si_record)
    assert excinfo.value.diagnostic["steps"] == [1, 2, 3, 4, 5]
    monkeypatch.setattr(incar_policy, "EARLY_STEP_ENCUT_MULTIPLIER", 0.8)
    with pytest.raises(IncarPolicyError):
        incar_policy.require_encut_covers_enmax(si_record["max_enmax_ev"], si_record)


@pytest.mark.parametrize("enmax", [0, -1, float("nan"), float("inf")])
def test_enmax_must_be_positive_and_finite(si_record, enmax):
    with pytest.raises(ValueError):
        incar_policy.require_encut_covers_enmax(enmax, si_record)


def test_copied_potcars_must_match_the_cutoff_record():
    record = search_cutoff_record(["Li", "O"])
    matching = [
        {"element": "Li", "potcar_symbol": "Li_sv", "enmax": 499.034},
        {"element": "O", "potcar_symbol": "O", "enmax": 400.0},
    ]
    incar_policy.require_potcars_match_cutoff_record(matching, record)
    for wrong in (
        [matching[0], {**matching[1], "enmax": 434.0}],          # different ENMAX
        [matching[0]],                                           # POTCAR missing
        [{**matching[0], "potcar_symbol": "Li"}, matching[1]],   # different dataset
    ):
        with pytest.raises(IncarPolicyError) as excinfo:
            incar_policy.require_potcars_match_cutoff_record(wrong, record)
        assert excinfo.value.code == incar_policy.POTCAR_ENMAX_MISMATCH_CODE


def test_write_incar_files(tmp_path, si_record):
    paths = write_incar_files(tmp_path, si_record)
    assert [path.name for path in paths] == [f"INCAR_{n}" for n in range(1, 6)]
    for path in paths:
        expected = (FIXTURES / "incar_Si" / path.name).read_text(encoding="utf-8")
        assert path.read_text(encoding="utf-8") == expected
