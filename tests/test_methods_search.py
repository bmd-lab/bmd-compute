"""The structure-search Methods section (docs/methods-gaps-spec.md 2.3): text, evidence, context, page."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import synthetic_enmax_metadata, use_enmax_metadata

from publication_methods import context as methods_context
from publication_methods import search_evidence
from publication_methods.search_render import PROVISIONAL_NOTE, build_search_methods, composition_kind

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _enmax(monkeypatch, tmp_path):
    use_enmax_metadata(monkeypatch, tmp_path / "enmax.json", synthetic_enmax_metadata())
    methods_context.clear_methods_cache()


@pytest.fixture
def plan():
    from backend.structure_search.search_plan import build_search_plan_from_formula

    return copy.deepcopy(build_search_plan_from_formula("Fe2O3").record)


def _evidence(plan, *, step4_dispersion=0, differ=None):
    steps = {}
    for step in range(1, 6):
        expected = plan["incar_files"][f"INCAR_{step}"]["sha256"]
        digests = {expected: 10}
        if differ == step:
            digests = {expected: 9, "0" * 64: 1}
        steps[str(step)] = {"records": 10, "incar_sha256": digests, "without_incar": 0,
                            "dispersion_applied": step4_dispersion if step == 4 else 0,
                            "dispersion_decided": 10 if step == 4 else 0}
    return {"archive": {"available": True}, "steps": steps, "vasp_version": "6.4.1"}


def _finalists(*, finished=2, total=2, versions=True):
    members = []
    for index in range(total):
        done = index < finished
        members.append({"key": f"results1-{index + 1}", "output_dir": f"/runs/f{index}",
                        "plan": {"modifiers": ["spin_polarised"]},
                        "outputs": {"energy_ev_per_atom": -7.0 - index, "dispersion_absent": True,
                                    "electronic_converged": True} if done else None})
    return {"status": "complete" if finished == total else "running", "members": members,
            "selection": {"energy_margin_mev_per_atom": 5.0,
                          "deduplication": {"tolerances": {"ltol": 0.1, "stol": 0.2, "angle_tol": 3.0}}},
            **({"analysis_versions": {"pymatgen": "2026.5.4", "pymatgen-core": "2026.7.16"}} if versions else {})}


def _static_evidence():
    return {"stages": [{"index": 1, "stage_type": "static", "vasp": {
        "available": True,
        "incar": {"ENCUT": 620, "ISMEAR": -5, "SIGMA": 0.05, "ISPIN": 2, "GGA": "PE"},
        "kpoints": {"style": "Gamma", "divisions": [6, 6, 6]},
        "potcars": [{"element": "Fe", "titel": "PAW_PBE Fe 06Sep2000"}, {"element": "O", "titel": "PAW_PBE O 08Apr2002"}],
    }}]}


def _methods(plan, **kwargs):
    evidence = kwargs.pop("evidence", None) or _evidence(plan)
    finalists = kwargs.pop("finalists", None) or _finalists()
    finalist_evidence = {m["key"]: _static_evidence() for m in finalists["members"]}
    return build_search_methods(plan, evidence, finalists, finalist_evidence)


# ----------------------------------------------------------------- text


def test_the_search_paragraph_states_the_plan_and_cites_uspex(plan):
    methods = _methods(plan)
    assert methods["subject"] == "structure_search" and methods["schema_version"] == 2
    first = methods["paragraphs"][0]
    spec = plan["search"]["spec"]
    assert "evolutionary algorithm of USPEX 25.0 [1–3] at fixed composition" in first
    assert f"a population of {spec['population_size']}" in first
    assert f"at most {spec['num_generations']} generations" in first
    assert f"stopCrit = {spec['stop_criterion']}, the search was to stop once the best structure had not changed" in first
    assert "The variation operators were the defaults of USPEX 25.0; BMD Compute does not set them." in first
    keys = [r["key"] for r in methods["references"][:3]]
    assert keys == ["oganov2006_uspex", "lyakhov2013_uspex", "oganov2011_uspex"]
    assert all(f"10.1063/1.2210932" in methods["bibtex"] for _ in [0])
    assert "Reference pending" not in methods["text"]


def test_variation_operators_are_described_without_numbers(plan):
    first = _methods(plan)["paragraphs"][0]
    sentence = first[first.index("The variation operators"):]
    assert not any(ch.isdigit() for ch in sentence.replace("25.0", ""))


def test_the_provisional_note_is_always_present_so_the_status_is_review(plan):
    methods = _methods(plan)
    assert methods["notes"][0] == PROVISIONAL_NOTE and methods["status"] == "review"


@pytest.mark.parametrize("calculation_type, expected", [(300, "fixed"), (301, "variable"), (None, None), ("3x0", None)])
def test_composition_kind_reads_the_calculation_type(calculation_type, expected):
    assert composition_kind(calculation_type) == expected


def test_stopcrit_is_worded_for_the_recorded_search_type(plan):
    variable = copy.deepcopy(plan)
    variable["search"]["spec"]["calculation_type"] = 301
    text = _methods(variable)["paragraphs"][0]
    assert "at variable composition" in text and "a structure could serve as a parent of new structures for at most" in text
    unknown = copy.deepcopy(plan)
    unknown["search"]["spec"].pop("calculation_type")
    methods = _methods(unknown)
    assert "The stopping criterion was stopCrit = " in methods["paragraphs"][0]
    assert any("defines stopCrit differently" in note for note in methods["notes"])


def test_the_ladder_follows_the_plan_incars_and_names_no_fixed_functional(plan):
    # INCAR policy 6 plan (USPEX PR D): PBEsol steps 1-3, r2SCAN 4-5, no +U, KSPACING on 3-5.
    # (v1.11.0, feb3628, pinned the PBE+U ladder here: one functional, U_eff on Fe d,
    # step 5 at 620 eV; the r2SCAN wording below was then checked on an edited plan.)
    methods = _methods(plan)
    ladder = methods["paragraphs"][1]
    assert "Each candidate was relaxed in 4 steps" in ladder and "VASP 6.4.1" in ladder
    assert "Steps 4 and 5 used the r²SCAN meta-generalised-gradient approximation" in ladder
    # PBEsol (GGA = PS, steps 1-3) is named from r2SCAN spec PR 7 and cited since its
    # reference was verified (r2SCAN spec section 13; until then pending; PR 6 named no
    # functional for those steps and said so in a note).
    assert "Steps 1, 2 and 3 used the PBEsol generalised-gradient approximation [" in ladder
    assert "The exchange–correlation functional of a search step could not be identified from the plan." \
        not in methods["notes"]
    assert not any("PBEsol (Perdew, Ruzsinszky" in n for n in methods["notes"])
    assert "perdew2008_pbesol" in {r["key"] for r in methods["references"]}
    assert "U_eff" not in ladder
    assert "Methfessel–Paxton smearing of order 1 and width 0.1 eV [" in ladder
    assert "Step 5 was a single point with a plane-wave cutoff of 680 eV" in ladder
    assert "the tetrahedron method with Blöchl corrections" in ladder
    assert "resolution 0.12 × 2π Å⁻¹ (USPEX KresolStart)" in ladder      # step 1
    assert "resolution 0.08 × 2π Å⁻¹" not in ladder                       # step 3 runs KSPACING
    assert "a k-point spacing (KSPACING) of 0.22 Å⁻¹" in ladder
    assert "set for each candidate from the band gap of step 3" in ladder
    assert "set for each candidate from the band gap of step 4" in ladder


def test_dispersion_is_described_only_when_the_evidence_shows_it(plan):
    assert "DFT-D3" not in _methods(plan)["paragraphs"][1]
    # A plan of INCAR policy 6 has no per-candidate DFT-D3 rule, whatever the evidence says.
    assert "DFT-D3" not in _methods(plan, evidence=_evidence(plan, step4_dispersion=3))["paragraphs"][1]
    # The rule of an INCAR policy 5 plan (v1.11.0, feb3628) is still described from its evidence.
    plan["screening_and_ranking"]["per_candidate_dispersion"] = {
        "step": 4, "method": "d3_bj", "incar_effect": {"IVDW": 12},
        "trigger_by_dimensionality": {"0": "dispersion.zero_dimensional_connectivity",
                                      "2": "dispersion.two_dimensional_connectivity"}}
    ladder = _methods(plan, evidence=_evidence(plan, step4_dispersion=3))["paragraphs"][1]
    assert "candidates whose bonded network was 0D or 2D included the DFT-D3 dispersion correction with " \
           "Becke–Johnson damping" in ladder
    assert "(3 of 10 step-4 relaxations)" in ladder


def test_an_executed_incar_that_differs_from_the_plan_gives_a_note(plan):
    assert not any("differ from the frozen plan" in n for n in _methods(plan)["notes"])
    notes = _methods(plan, evidence=_evidence(plan, differ=2))["notes"]
    assert "Some executed INCARs of step 2 differ from the frozen plan's INCAR_2 (1 of 10)." in notes


def test_finalists_paragraph_and_unfinished_finalists(plan):
    methods = _methods(plan)
    final = methods["paragraphs"][2]
    assert "within 5 meV/atom of the lowest search energy per atom" in final
    assert "StructureMatcher of pymatgen 2026.5.4 (pymatgen-core 2026.7.16)" in final and "ltol 0.1" in final
    assert "without a dispersion correction, using the generalised-gradient approximation" in final
    assert "a Γ-centred 6 × 6 × 6 k-point mesh" in final
    assert "No search can guarantee that the global minimum was found." in final
    running = _methods(plan, finalists=_finalists(finished=1, total=2))
    assert any("1 of 2 finalist statics have not finished" in n for n in running["notes"])
    unrecorded = _methods(plan, finalists=_finalists(versions=False))
    assert any("selected the finalists was not recorded" in n for n in unrecorded["notes"])


def test_finalists_of_selection_policy_2_say_bmd_grouped_none(plan):
    # Selection policy 2 (Lee Burton, 28 Dec 2026): no StructureMatcher, so no pymatgen mention
    # or tolerances; the policy 1 record above (v1.11.0, feb3628) keeps its own sentence.
    finalists = _finalists()
    finalists["selection"] = {"policy_version": 2, "energy_margin_mev_per_atom": 5.0,
                              "deduplication": {"method": "none by BMD"}}
    methods = _methods(plan, finalists=finalists)
    final = methods["paragraphs"][2]
    assert ("Every candidate within 5 meV/atom of the lowest search energy per atom (no grouping by BMD; "
            "USPEX's fingerprint tolerance was the only duplicate removal) was recalculated") in final
    assert "StructureMatcher" not in final and "ltol" not in final
    assert not any("selected the finalists was not recorded" in n for n in methods["notes"])


def test_the_text_is_deterministic(plan):
    assert _methods(plan) == _methods(copy.deepcopy(plan))


def test_an_unreadable_plan_gives_no_section():
    assert build_search_methods(None)["status"] == "unavailable"


# ----------------------------------------------------------------- evidence on POWER


def _archive(search_dir: Path, plan, *, step, request_id, appended=None, dispersion=None):
    folder = search_dir / "bmd_evidence" / "steps" / request_id
    folder.mkdir(parents=True)
    text = plan["incar_files"][f"INCAR_{step}"]["text"] + (appended + "\n" if appended else "")
    (folder / "INCAR").write_bytes(text.encode("utf-8"))  # bytes, as on POWER (no newline translation)
    launch = {"status": 0, **({"incar_appended": appended} if appended else {}),
              **({"dispersion_decision": dispersion} if dispersion else {})}
    (folder / "record.json").write_text(json.dumps({"step": step, "launch": launch}), encoding="utf-8")


def test_the_collector_reads_the_archive_and_matches_the_plan(plan, tmp_path):
    search = tmp_path / "search"
    _archive(search, plan, step=1, request_id="a", appended="MAGMOM = 2*5.0 3*0.6")
    _archive(search, plan, step=4, request_id="b", appended="IVDW = 12\nMAGMOM = 2*5.0 3*0.6",
             dispersion={"applied": True})
    _archive(search, plan, step=4, request_id="c", appended="MAGMOM = 2*5.0 3*0.6", dispersion={"applied": False})
    calcfold = search / "Calcfold_1_1"
    calcfold.mkdir()
    (calcfold / "vasprun.xml").write_text('<modeling><generator><i type="string" name="version">6.4.1 </i>'
                                          "</generator>", encoding="utf-8")
    evidence = search_evidence.collect_search_evidence({"search_dir": str(search)})
    assert evidence["archive"]["available"] and evidence["vasp_version"] == "6.4.1"
    assert evidence["steps"]["1"]["incar_sha256"] == {plan["incar_files"]["INCAR_1"]["sha256"]: 1}
    assert evidence["steps"]["4"]["incar_sha256"] == {plan["incar_files"]["INCAR_4"]["sha256"]: 2}
    assert evidence["steps"]["4"]["dispersion_applied"] == 1 and evidence["steps"]["4"]["dispersion_decided"] == 2
    missing = search_evidence.collect_search_evidence({"search_dir": str(tmp_path / "none")})
    assert missing["archive"]["available"] is False and missing["steps"] == {}


def test_the_remote_script_runs_standalone(plan, tmp_path):
    search = tmp_path / "search"
    _archive(search, plan, step=5, request_id="z")
    static = str(tmp_path / "f0")
    contexts = {"results1-1": {"run_dir": static, "stages": [
        {"index": 1, "stage_type": "static", "theory": None, "modifiers": [], "dir": static}]}}
    source = methods_context.remote_search_evidence_source(str(search), contexts)
    script = tmp_path / "remote.py"
    script.write_text(source, encoding="utf-8")
    completed = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    # Sections: the search, then each finalist's run and stage (item 31: no cap on the output).
    assert methods_context.search_section_names(contexts) == [
        "search", "finalist:results1-1/run", "finalist:results1-1/stage:1"]
    search_evidence, finalists = methods_context.search_evidence_from_stdout(completed.stdout, contexts, stopped="")
    assert search_evidence["steps"]["5"]["records"] == 1
    assert finalists["results1-1"]["stages"][0]["vasp"]["available"] is False
    assert hashlib.sha256(plan["incar_files"]["INCAR_5"]["text"].encode()).hexdigest() in \
        search_evidence["steps"]["5"]["incar_sha256"]


def test_finalist_contexts_cover_finished_statics_only():
    contexts = methods_context.finalist_contexts(_finalists(finished=1, total=2))
    assert list(contexts) == ["results1-1"]
    assert contexts["results1-1"]["stages"][0] == {"index": 1, "stage_type": "static", "theory": None,
                                                   "modifiers": ["spin_polarised"], "dir": "/runs/f0"}


# ----------------------------------------------------------------- page context


def test_with_search_methods_adds_the_section_and_never_raises(plan):
    page = {"state": "SEARCH_COMPLETED", "results": {"summary": {}}, "finalists": _finalists()}
    calls = []

    def collect(attempt_id, finalists):
        calls.append(attempt_id)
        return plan, _evidence(plan), {m["key"]: _static_evidence() for m in finalists["members"]}

    added = methods_context.with_search_methods(page, "attempt-1", collect=collect)
    assert added["methods"]["subject"] == "structure_search" and "methods" not in page
    again = methods_context.with_search_methods(page, "attempt-1", collect=collect)
    assert again["methods"] == added["methods"] and calls == ["attempt-1"]  # cached

    def broken(attempt_id, finalists):
        raise RuntimeError("POWER unreachable")

    methods_context.clear_methods_cache()
    assert methods_context.with_search_methods(page, "attempt-1", collect=broken) == page
    running = {**page, "state": "RUNNING"}
    assert methods_context.with_search_methods(running, "attempt-1", collect=broken) == running
    assert methods_context.with_search_methods({**page, "results": None}, "attempt-1", collect=broken)["results"] is None


@pytest.mark.parametrize("state, phrase", [("SEARCH_CANCELLED", "it was cancelled"),
                                           ("SEARCH_TIMED_OUT", "it reached its walltime"),
                                           ("SEARCH_FAILED", "it failed")])
def test_a_search_that_did_not_complete_gets_methods_that_say_so(plan, state, phrase):
    # Item 31 (28 Dec 2026): Methods for every returned result, the state in the text (v1.11.0,
    # feb3628: SEARCH_COMPLETED only).
    page = {"state": state, "results": {"summary": {}}, "finalists": _finalists()}

    def collect(attempt_id, finalists):
        return plan, _evidence(plan), {m["key"]: _static_evidence() for m in finalists["members"]}

    methods_context.clear_methods_cache()
    added = methods_context.with_search_methods(page, f"attempt-{state}", collect=collect)
    first = added["methods"]["paragraphs"][0]
    assert f"The search did not complete: {phrase} ({state})" in first
    assert "the candidates are those USPEX evaluated before it ended" in first
    completed = _methods(plan)["paragraphs"][0]
    assert "did not complete" not in completed


def test_the_search_page_includes_the_shared_card_and_resume_links(plan):
    import main

    source = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    section = source[source.index('{% elif page_mode == "structure_search" %}'):source.index('{% elif page_mode == "phase_diagram" %}')]
    assert '{% set methods = ss.methods %}' in section and '{% include "_methods_card.html" %}' in section
    assert 'action="/resume"' in section and 'name="load_results" value="true"' in section
    card = main.templates.get_template("_methods_card.html").render(methods=_methods(plan))
    assert "data-methods-section" in card and "Check before use" in card and "data-copy-input" in card
    assert "USPEX 25.0 [1–3]" in card
    assert main.templates.get_template("_methods_card.html").render(methods={"status": "unavailable"}).strip() == ""


def test_finalist_selection_records_its_analysis_versions():
    from importlib import metadata

    from compute_api.structure_search_browser_finalists import _analysis_versions

    versions = _analysis_versions()
    assert versions.get("pymatgen-core") == metadata.version("pymatgen-core")


def test_the_new_modules_stay_outside_the_runtime_package():
    from backend.runtime_package import build_runtime_package_manifest

    manifest = build_runtime_package_manifest()
    assert not any("search_render" in path or "search_evidence" in path for path in manifest)
    for path in (ROOT / "backend").rglob("*.py"):
        assert "publication_methods" not in path.read_text(encoding="utf-8"), path


def test_every_archive_record_is_read_whole(plan, tmp_path):
    """R19, R23 (28 Dec 2026): every record listed, each file read whole (up to v1.11.0, feb3628: at
    most 20000 records, files above 1 MiB skipped)."""

    search = tmp_path / "search"
    steps = search / "bmd_evidence" / "steps"
    steps.mkdir(parents=True)
    record = json.dumps({"step": 2, "launch": {"status": 0}})
    for index in range(20_001):
        folder = steps / f"r{index:05d}"
        folder.mkdir()
        (folder / "record.json").write_text(record, encoding="utf-8")
    big = steps / "r99999"
    big.mkdir()
    (big / "record.json").write_text(json.dumps({"step": 3, "launch": {"status": 0}, "padding": "x" * (1024 * 1024 + 1)}),
                                     encoding="utf-8")
    evidence = search_evidence.collect_search_evidence({"search_dir": str(search)})
    assert evidence["archive"] == {"available": True}
    assert evidence["steps"]["2"]["records"] == 20_001 and evidence["steps"]["3"]["records"] == 1
