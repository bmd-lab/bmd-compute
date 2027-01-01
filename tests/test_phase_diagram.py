"""Phase diagram: review, submission, tracking and hull (recipe policy 2, r2SCAN).

No test reaches POWER or the Materials Project: the source run, the MP query,
the machine-API execution, the attempt lookup and the remote read are all
replaced by stand-ins; planning uses BMD Compute's real planner.

BMD standard 3 (r2SCAN spec section 5): every hull entry is an r2SCAN static
(MP24StaticMaker) with MP24's k-point rule, no +U and no dispersion. The
v1.11.0 PBE tests of BMD's 0.020 k-point rule and of the hull-wide +U
comparison are reproduced by v1.11.0 (feb3628).
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient
from pymatgen.core import Lattice, Structure

import main
from backend.calculations.phase_diagram_recipe import POLICY
from backend.calculations.r2scan_standard import KSPACING_UNKNOWN_GAP
from backend.monitoring import RESUMED_SUBMISSION_SPEC_KEY
from backend.remote import RemoteCommandResult, RemoteRunner
from phase_diagram import compatibility, mp_source, page, planning, selection, service, source_run
from phase_diagram.compatibility import (
    REASON_KPOINTS,
    RunRecord,
    kpoint_rule_reason,
    select_hull_runs,
)
from backend.structure_search.potcar import bmd_potcar_symbol
from phase_diagram.groups import GroupStore
from phase_diagram.hull import HullEntry, build_hull, plot_figure
from phase_diagram.mp_source import Candidate

CUBIC_4 = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
SECRET = "sk-test-not-a-real-key-7f3a"


# --- structures ------------------------------------------------------------------


def _fcc(symbol, a):
    return Structure(Lattice.cubic(a), [symbol] * 4, [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])


def _bcc(symbol, a):
    return Structure(Lattice.cubic(a), [symbol] * 2, [[0, 0, 0], [0.5, 0.5, 0.5]])


def _cuau_l10():
    return Structure(Lattice.tetragonal(2.81, 3.67), ["Cu", "Au"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def _cu3au():
    return Structure(Lattice.cubic(3.75), ["Au", "Cu", "Cu", "Cu"], [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])


def _candidate(material_id, structure, e_above_hull, **kwargs):
    return Candidate(
        material_id=material_id,
        formula=structure.composition.reduced_formula,
        structure=structure,
        energy_above_hull=e_above_hull,
        nsites=len(structure),
        spacegroup=kwargs.pop("spacegroup", ""),
        **kwargs,
    )


# --- k-point rule (MP24) --------------------------------------------------------------


def test_the_required_kspacing_is_mp24s_for_a_static_with_no_previous_job():
    # v1.11.0: BMD's static k-point rule bmd_compute.static_kpoints/1, 0.020 1/A.
    assert planning.REQUIRED_KSPACING == KSPACING_UNKNOWN_GAP == 0.22
    assert planning.REQUIRED_KPOINT_RULE == "MP24 auto_kspacing: KSPACING 0.22, no KPOINTS file"


def test_mp24s_kspacing_without_a_kpoints_file_passes():
    assert kpoint_rule_reason({"kpoints_file": False, "incar_kspacing": 0.22}) is None


@pytest.mark.parametrize(
    "outputs",
    [
        # A KPOINTS file sets the mesh (e.g. a policy-1 static at BMD's 0.020 rule).
        {"kpoints_file": True, "incar_kspacing": 0.22, "kpoints_text": "bmd_compute.static_kpoints/1\n0\nGamma\n13 13 13\n"},
        {"kpoints_file": False, "incar_kspacing": None},
        {"kpoints_file": False, "incar_kspacing": 0.5},
        {"kpoints_file": False, "incar_kspacing": 0.3},
        # A record read before the reader reported KPOINTS presence.
        {"incar_kspacing": 0.22},
    ],
)
def test_any_other_mesh_is_excluded(outputs):
    assert kpoint_rule_reason(outputs) == REASON_KPOINTS


# --- compatibility -----------------------------------------------------------------


def _outputs(composition, energy, *, potcars=None, u=None, kspacing=0.22, kpoints_file=False, converged=True,
             ispin=2, ivdw=None, noncollinear=None):
    elements = list(composition)
    # The BMD standard's POTCAR (MP24's table) for each element. Up to v1.11.0 (feb3628) the
    # fixtures used the bare element symbol, which no check compared with the table.
    potcars = potcars or [f"PAW_PBE {bmd_potcar_symbol(el)} 06Sep2000" for el in elements]
    # MP24StaticMaker writes METAGGA = R2scan and no GGA.
    parameters = {"GGA": None, "METAGGA": "R2scan", "LHFCALC": False, "LDAU": bool(u), "ISPIN": ispin, "IVDW": ivdw}
    if noncollinear is not None:
        parameters["LNONCOLLINEAR"] = noncollinear
    if u:
        parameters["LDAUU"] = [u.get(el, 0.0) for el in elements]
    return {
        "final_energy_ev": energy,
        "natoms": int(sum(composition.values())),
        "composition": composition,
        "electronic_converged": converged,
        "initial_lattice": CUBIC_4,
        "potcar_symbols": potcars,
        "parameters": parameters,
        "kpoints_file": kpoints_file,
        "incar_kspacing": kspacing,
    }


def _record(job, composition, energy, **kwargs):
    recipe = kwargs.pop("recipe", POLICY)
    functional = kwargs.pop("potcar_functional", "PBE_64")
    return RunRecord(
        job_id=str(job),
        run_dir=f"/bmd-db/guest/flows/run_{job}",
        recipe=recipe,
        potcar_functional=functional,
        output_dir=f"/bmd-db/guest/flows/run_{job}",
        outputs=_outputs(composition, energy, **kwargs),
    )


def test_each_per_run_requirement_excludes_with_its_reason():
    records = [
        _record(1, {"Cu": 1}, -4.0),
        _record(2, {"Cu": 1}, -4.0, recipe="relaxed_energy"),
        _record(3, {"Cu": 1}, -4.0, potcar_functional="PBE_54"),
        _record(4, {"Cu": 1}, -4.0, converged=False),
        _record(5, {"Cu": 1}, -4.0, kpoints_file=True),
        RunRecord(job_id="6", run_dir="/r6", recipe=POLICY, potcar_functional="PBE_64", outputs={"error": "no vasprun.xml"}),
        _record(7, {"Cu": 1}, -4.0, ivdw=12),
        _record(8, {"Cu": 1}, -4.0, ispin=1),
        _record(9, {"Cu": 1, "O": 1}, -9.0, u={"Cu": 4.0}),
        _record(10, {"Cu": 1}, -4.0),
    ]
    # Plain PBE (v1.11.0's required functional) on the current recipe policy.
    records[0].outputs["parameters"].update(METAGGA=None, GGA="PE")
    # An r2SCAN hybrid is not the standard either.
    records[9].outputs["parameters"]["LHFCALC"] = True
    on_hull, excluded = select_hull_runs(records)
    assert on_hull == []
    reasons = {record.job_id: record.reasons for record in excluded}
    assert reasons["1"] == [compatibility.REASON_FUNCTIONAL]
    assert reasons["2"] == [compatibility.REASON_RECIPE]
    assert reasons["3"] == [compatibility.REASON_POTCAR_SET]
    assert reasons["4"] == [compatibility.REASON_SCF]
    assert reasons["5"] == [REASON_KPOINTS]
    assert reasons["6"][0].startswith(compatibility.REASON_UNFINISHED)
    assert reasons["7"] == [compatibility.REASON_DISPERSION]
    assert reasons["8"] == [compatibility.REASON_SPIN]
    assert reasons["9"] == [compatibility.REASON_DFT_U]
    assert reasons["10"] == [compatibility.REASON_FUNCTIONAL]


def test_the_reasons_read_as_the_spec_words_them():
    assert compatibility.REASON_FUNCTIONAL == "functional is not r2SCAN (earlier BMD standard)"
    assert compatibility.REASON_DFT_U == "r2SCAN standard runs carry no +U"


def test_an_earlier_standard_static_is_excluded_as_not_r2scan():
    # A recipe-policy-1 static (v1.11.0: PBE) is never put on a policy-2 hull.
    record = _record(1, {"Cu": 1}, -4.0, recipe="bmd_compute.phase_diagram_static/1")
    record.outputs["parameters"].update(METAGGA=None, GGA="PE")
    on_hull, excluded = select_hull_runs([record])
    assert on_hull == [] and excluded[0].reasons == [compatibility.REASON_FUNCTIONAL]
    assert compatibility.EARLIER_STANDARD_RECIPES == frozenset({"bmd_compute.phase_diagram_static/1"})


def test_an_r2scan_static_passes_whatever_the_case_of_metagga():
    for metagga in ("R2scan", "R2SCAN", "r2scan"):
        record = _record(1, {"Cu": 1}, -4.0)
        record.outputs["parameters"]["METAGGA"] = metagga
        on_hull, excluded = select_hull_runs([record])
        assert excluded == [] and len(on_hull) == 1, metagga


def test_a_noncollinear_soc_static_counts_as_spin_polarised():
    on_hull, excluded = select_hull_runs([_record(1, {"Au": 1}, -3.0, ispin=1, noncollinear=True)])
    assert excluded == [] and len(on_hull) == 1


def test_any_plus_u_run_is_refused_per_run_so_no_hull_mixes_u():
    # v1.11.0 compared +U values element by element and refused a mixed hull;
    # under r2SCAN any LDAU run is itself excluded (r2SCAN spec section 5).
    records = [
        _record(1, {"Fe": 2}, -16.0),
        _record(2, {"Fe": 4, "O": 6}, -60.0, u={"Fe": 5.3}),
        _record(3, {"O": 2}, -9.8),
        _record(4, {"Fe": 1, "O": 1}, -14.0, u={"Fe": 5.3}),
    ]
    on_hull, excluded = select_hull_runs(records)
    assert sorted(record.job_id for record in on_hull) == ["1", "3"]
    assert {record.job_id: record.reasons for record in excluded} == {
        "2": [compatibility.REASON_DFT_U], "4": [compatibility.REASON_DFT_U]
    }


def test_a_run_with_another_potcar_than_the_standard_is_excluded_on_its_own():
    # Item 7 and Q7 (Lee Burton, 28 Dec 2026): the standard's POTCAR (MP24's table) decides
    # which run is excluded. History: up to v1.11.0 (feb3628) this was
    # test_one_potcar_per_element: runs 1 (Cu_pv) and 2, 3 (Cu) disagreed, and
    # treatment_conflicts refused the whole hull, saying which runs used which POTCAR.
    records = [
        _record(1, {"Cu": 1}, -4.0, potcars=["PAW_PBE Cu 06Sep2000"]),
        _record(2, {"Cu": 1}, -4.0),
        _record(3, {"Cu": 2}, -8.0),
    ]
    on_hull, excluded = select_hull_runs(records)
    assert [record.job_id for record in on_hull] == ["2", "3"]
    assert {record.job_id: record.reasons for record in excluded} == {
        "1": ["POTCAR Cu for Cu, the standard is Cu_pv"]
    }


def test_when_no_run_uses_the_standard_potcar_all_are_excluded():
    records = [_record(job, {"Cu": 1}, -4.0, potcars=["PAW_PBE Cu 06Sep2000"]) for job in (1, 2)]
    on_hull, excluded = select_hull_runs(records)
    assert on_hull == [] and len(excluded) == 2


# --- hull ---------------------------------------------------------------------------


def _binary_entries():
    return [
        HullEntry("a", {"Cu": 1}, -4.0),
        HullEntry("b", {"Au": 1}, -3.0),
        HullEntry("ab", {"Cu": 1, "Au": 1}, -9.0),
        HullEntry("a3b", {"Cu": 3, "Au": 1}, -16.0),
    ]


def test_hull_energies_and_stability():
    payload = build_hull(("Cu", "Au"), _binary_entries())
    assert payload["status"] == "ok"
    rows = {row["entry_id"]: row for row in payload["rows"]}
    assert rows["ab"]["stable"] and rows["ab"]["e_above_hull_mev"] == 0.0
    assert rows["ab"]["formation_energy_per_atom_ev"] == pytest.approx(-1.0)
    assert rows["a3b"]["e_above_hull_mev"] == pytest.approx(250.0)
    assert set(payload["stable"]) == {"Cu", "Au", "CuAu"}
    assert plot_figure(payload)["data"]


def test_the_plot_cut_is_stated_and_a_phase_above_it_stays_in_the_table():
    # PLOT_UNSTABLE_CUTOFF_EV is a display choice of the plot only (Lee
    # Burton, 28 Dec 2026): the payload carries the constant for the caption,
    # and a phase above it (CuAu3-like a3b, 250 meV/atom) is still a table row.
    from phase_diagram.hull import PLOT_UNSTABLE_CUTOFF_EV

    # A second Cu3Au, 100 meV/atom above the hull (below the cut): plotted.
    entries = [*_binary_entries(), HullEntry("a3b_close", {"Cu": 3, "Au": 1}, -16.6)]
    payload = build_hull(("Cu", "Au"), entries)
    assert payload["plot_unstable_cutoff_ev"] == PLOT_UNSTABLE_CUTOFF_EV == 0.2
    rows = {row["entry_id"]: row for row in payload["rows"]}
    assert rows["a3b"]["e_above_hull_mev"] > 1000 * PLOT_UNSTABLE_CUTOFF_EV
    assert rows["a3b_close"]["e_above_hull_mev"] == pytest.approx(100.0)
    plotted = json.dumps(plot_figure(payload))
    assert "(a3b_close)" in plotted and "(a3b)" not in plotted
    assert build_hull(("Cu", "Au"), _binary_entries(), with_plot=False)["plot_unstable_cutoff_ev"] is None


def test_a_missing_endpoint_returns_every_entry_without_hull_values():
    # Audit item 27 (28 Dec 2026): rows with formula, energy and source; hull fields null
    # (v1.11.0, feb3628: "missing_endpoints" with no rows).
    entries = [e for e in _binary_entries() if e.entry_id != "b"]
    payload = build_hull(("Cu", "Au"), entries)
    assert payload["status"] == "missing_endpoints" and payload["missing_endpoints"] == ["Au"]
    assert sorted(row["entry_id"] for row in payload["rows"]) == sorted(e.entry_id for e in entries)
    for row in payload["rows"]:
        entry = next(e for e in entries if e.entry_id == row["entry_id"])
        assert row["energy_per_atom_ev"] == pytest.approx(entry.energy_ev / sum(entry.composition.values()), abs=1e-6)
        assert row["e_above_hull_mev"] is None and row["stable"] is None
        assert row["formation_energy_per_atom_ev"] is None and row["decomposition"] is None
    assert payload["stable"] == [] and "plot_json" not in payload


def test_no_entries():
    assert build_hull(("Cu", "Au"), [])["status"] == "empty"


# --- Materials Project source ---------------------------------------------------------


def test_subsystems():
    assert mp_source.subsystems(("Cu", "Au")) == ["Au", "Cu", "Au-Cu"]
    assert len(mp_source.subsystems(("Li", "Fe", "O", "P"))) == 15


def test_not_configured_without_the_key():
    assert mp_source.configuration_problem({}) == "key"
    with pytest.raises(mp_source.MaterialsProjectNotConfigured):
        mp_source.fetch_experimental_phases(("Cu",), environ={})


def test_not_configured_without_mp_api(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_mp_api(name, *args, **kwargs):
        if name.startswith("mp_api"):
            raise ImportError("no mp_api")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_mp_api)
    assert mp_source.configuration_problem({"MP_API_KEY": SECRET}) == "mp-api"


def test_a_failing_request_names_only_its_kind(caplog):
    def failing(elements):
        raise RuntimeError(f"401 Unauthorized for X-API-KEY {SECRET}")

    with caplog.at_level(logging.DEBUG), pytest.raises(mp_source.MaterialsProjectRequestFailed) as info:
        mp_source.fetch_experimental_phases(("Cu",), fetch=failing)
    assert info.value.kind == "RuntimeError"
    assert SECRET not in str(info.value) and info.value.__cause__ is None
    assert SECRET not in caplog.text


# --- selection ------------------------------------------------------------------------


def test_mp_ids_are_taken_as_mp_returns_them():
    """Selection policy 2 (Lee Burton, 28 Dec 2026): BMD merges no MP phases. History: up to v1.11.0
    (feb3628) this was test_duplicates_are_merged_keeping_the_lowest (mp-2 merged into mp-30)."""

    cu_a, cu_b = _fcc("Cu", 3.61), _fcc("Cu", 3.62)
    result = selection.select_phases(("Cu",), [_candidate("mp-2", cu_b, 0.001), _candidate("mp-30", cu_a, 0.0)])
    assert [c.material_id for c in result.selected] == ["mp-30", "mp-2"]
    assert not hasattr(selection, "deduplicate")
    assert selection.selection_record()["policy_version"] == 2


def test_ranking_limit_and_cutoff():
    au, cu = _fcc("Au", 4.08), _fcc("Cu", 3.61)
    candidates = [_candidate("mp-81", au, 0.0), _candidate("mp-30", cu, 0.0)]
    # 40 distinct Cu-Au cells (scaled CuAu) with increasing energy above hull
    for index in range(40):
        structure = Structure(Lattice.tetragonal(2.8 + 0.1 * index, 3.7 + 0.13 * index), ["Cu", "Au"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        candidates.append(_candidate(f"mp-{1000 + index}", structure, 0.01 * (index + 1)))
    result = selection.select_phases(("Au", "Cu"), candidates, limit=30)
    assert len(result.selected) == 30
    assert [c.material_id for c in result.selected[:2]] == ["mp-30", "mp-81"]  # ties: fewer atoms, then ID
    assert result.cutoff_ev_per_atom == pytest.approx(0.28)
    assert len(result.left_out) == 12
    assert all(c.energy_above_hull >= 0.28 for c in result.left_out)


def test_fewer_than_the_limit_takes_all():
    result = selection.select_phases(("Au", "Cu"), [_candidate("mp-81", _fcc("Au", 4.08), 0.0), _candidate("mp-30", _fcc("Cu", 3.61), 0.0)])
    assert len(result.selected) == 2 and result.left_out == [] and result.cutoff_ev_per_atom is None


def test_the_bmd_compound_replaces_its_matching_mp_phase():
    candidates = [
        _candidate("mp-81", _fcc("Au", 4.08), 0.0),
        _candidate("mp-30", _fcc("Cu", 3.61), 0.0),
        _candidate("mp-522", _cuau_l10(), 0.0),
        _candidate("mp-2258", _cu3au(), 0.0),
    ]
    # The phases MP's own structure search matched (policy 2); up to v1.11.0 (feb3628) BMD's
    # StructureMatcher chose them from target_structure.
    result = selection.select_phases(("Au", "Cu"), candidates, target_structure=_cuau_l10(),
                                     target_match_ids=["mp-522"])
    assert [c.material_id for c in result.dropped_as_target] == ["mp-522"]
    assert "mp-2258" in {c.material_id for c in result.selected}
    unmatched = selection.select_phases(("Au", "Cu"), candidates, target_structure=_cuau_l10())
    assert unmatched.dropped_as_target == [] and "mp-522" in {c.material_id for c in unmatched.selected}


def _fake_mp_api(monkeypatch, found, version="0.46.5"):
    import sys
    import types

    calls = []

    class Rester:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def find_structure(self, structure, **kwargs):
            calls.append(kwargs)
            return found

    settings = types.ModuleType("mp_api.client.core.settings")
    settings.MAPI_CLIENT_SETTINGS = types.SimpleNamespace(LTOL=0.2, STOL=0.3, ANGLE_TOL=5)
    for name in ("mp_api", "mp_api.client", "mp_api.client.core"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "mp_api.client.core.settings", settings)
    monkeypatch.setattr(mp_source, "_rester", lambda: Rester())
    monkeypatch.setattr(mp_source, "_package_version", lambda name: {"mp-api": version}.get(name, "0.87.1"))
    return calls


def test_the_target_match_is_mp_find_structure_with_every_match(monkeypatch):
    calls = _fake_mp_api(monkeypatch, ["mp-522", "mp-1234"])
    match = mp_source.fetch_target_matches(_cuau_l10(), find=mp_source._mp_api_find_target)
    assert calls == [{"allow_multiple_results": True}]
    assert match["material_ids"] == ["mp-522", "mp-1234"]
    assert match["statement"] == "MP's structure search matched mp-522, mp-1234"
    assert match["mp_api_version"] == "0.46.5" and match["emmet_core_version"] == "0.87.1"
    assert match["tolerances"] == {"ltol": 0.2, "stol": 0.3, "angle_tol": 5.0}
    assert "ElementComparator" in match["matcher"]


def test_no_mp_match_is_stated_and_another_mp_api_version_is_not_described(monkeypatch):
    _fake_mp_api(monkeypatch, [], version="0.47.0")
    match = mp_source.fetch_target_matches(_cuau_l10(), find=mp_source._mp_api_find_target)
    assert match["material_ids"] == [] and match["statement"] == "no MP entry matches"
    assert match["matcher"] == "as configured by mp-api 0.47.0; not checked by BMD for this version"


def test_a_failing_structure_search_names_only_its_kind(caplog):
    def failing(structure):
        raise RuntimeError(f"401 Unauthorized for X-API-KEY {SECRET}")

    with caplog.at_level(logging.DEBUG), pytest.raises(mp_source.MaterialsProjectRequestFailed) as info:
        mp_source.fetch_target_matches(_cuau_l10(), find=failing)
    assert info.value.kind == "RuntimeError" and SECRET not in str(info.value) and SECRET not in caplog.text


def test_an_element_without_an_experimental_phase_stops_the_diagram():
    with pytest.raises(selection.SelectionError, match="Au"):
        selection.select_phases(("Au", "Cu"), [_candidate("mp-30", _fcc("Cu", 3.61), 0.0)])


def test_safeguard_adds_an_element_reference_cut_by_the_limit():
    candidates = [_candidate("mp-30", _fcc("Cu", 3.61), 0.0), _candidate("mp-81", _fcc("Au", 4.08), 0.05)]
    candidates.append(_candidate("mp-522", _cuau_l10(), 0.0))
    result = selection.select_phases(("Au", "Cu"), candidates, limit=2)
    assert result.added_by_safeguard == ["Au"]
    assert {c.material_id for c in result.selected} == {"mp-30", "mp-522", "mp-81"}


# --- the source run (unlock) ------------------------------------------------------------


def _relaxed_energy_spec(structure, desired_output="relaxed_energy"):
    from pymatgen.io.vasp import Poscar

    plan = main.plan_calculation_request(
        structure_text=Poscar(structure).get_str(), fmt="poscar", desired_output=desired_output, timestamp="20261218-120000"
    )
    spec = json.loads(json.dumps(plan.submission_spec, default=str))
    spec.setdefault("paths", {})["run_dir"] = "/bmd-db/guest/flows/run_x"
    return spec


def _monitor(spec, summary="SUCCESS", state=None):
    def monitor(job_id):
        return {
            "status": "success",
            "summary": summary,
            "slurm_state": state or ("COMPLETED" if summary == "SUCCESS" else "RUNNING"),
            "exit_code": "0:0",
            "job_id": job_id,
            RESUMED_SUBMISSION_SPEC_KEY: spec,
        }

    return monitor


def _converged(directory):
    return {"status": "converged", "energy_per_atom_ev": -4.5}


def _poscar(structure):
    from pymatgen.io.vasp import Poscar

    return Poscar(structure).get_str()


@pytest.mark.parametrize("desired_output", ["relaxed_energy", "relaxed_structure"])
def test_a_finished_r2scan_relaxation_unlocks_with_its_relaxed_structure(desired_output):
    # BMD standard 3: the target's geometry is the r2SCAN-relaxed structure, the
    # CONTCAR of the run's last relaxation (the MP24RelaxMaker job, stage 2;
    # v1.11.0: the PBE two-pass relaxation of Relaxed Energy).
    from backend.calculations.registry import workflow_stage_directories
    from backend.results import workflow_spec_from_submission_spec

    spec = _relaxed_energy_spec(_cuau_l10(), desired_output)
    read = []
    outcome_read = []
    run = source_run.load_source_run(
        "4242", monitor=_monitor(spec), read_text=lambda path: read.append(path) or _poscar(_cuau_l10()),
        read_outcome=lambda directory: outcome_read.append(directory) or _converged(directory),
    )
    assert run.elements == ("Au", "Cu") and run.formula == "CuAu"
    assert run.d3_in_relaxation is False and run.recipe == desired_output
    relax_dir = workflow_stage_directories(workflow_spec_from_submission_spec(spec))[1]
    assert read == [run.contcar_path] == [f"/bmd-db/guest/flows/run_x/{relax_dir}/CONTCAR"]
    assert outcome_read == [f"/bmd-db/guest/flows/run_x/{relax_dir}"]
    assert run.job_state == "COMPLETED" and run.relaxation_outcome == {"status": "converged"}
    assert source_run.unlocks_phase_diagram(spec) is True


@pytest.mark.parametrize("desired_output", ["electronic_dos", "electronic_band_structure"])
def test_an_hse06_run_unlocks_through_its_r2scan_relaxation(desired_output):
    # Spec PR 7: the HSE06 DOS and band structure relax with the r2SCAN standard.
    spec = _relaxed_energy_spec(_cuau_l10(), desired_output)
    assert source_run.unlocks_phase_diagram(spec) is True
    directory, d3, recipe = source_run.relaxation_location(spec)
    assert d3 is False and recipe == desired_output


def test_a_pbe_relaxation_does_not_unlock():
    # A PBE relaxation (phonons, Custom PBE chains, every run before v2.0.0)
    # does not unlock the r2SCAN phase-diagram static (v1.11.0: it did, for
    # the PBE recipe policy 1).
    from backend.calculations.models import StageSpec, StageType, Theory, WorkflowSpec

    spec = _relaxed_energy_spec(_cuau_l10())
    workflow = WorkflowSpec([StageSpec(StageType.RELAX, Theory.PBE), StageSpec(StageType.RELAX, Theory.PBE)])
    spec["flow_spec"]["workflow_spec"] = workflow.to_dict()
    spec["flow_spec"].pop("calculation_spec", None)
    assert source_run.unlocks_phase_diagram(spec) is False
    with pytest.raises(source_run.LockedError, match="is not the BMD standard r2SCAN relaxation"):
        source_run.relaxation_location(spec)


def test_a_custom_r2scan_relaxation_unlocks_too():
    # An unmarked Custom r2SCAN relaxation builds the same MP24RelaxMaker job.
    from backend.calculations.models import StageSpec, StageType, Theory, WorkflowSpec

    spec = _relaxed_energy_spec(_cuau_l10())
    workflow = WorkflowSpec([StageSpec(StageType.RELAX, Theory.PBESOL), StageSpec(StageType.RELAX, Theory.R2SCAN)])
    spec["flow_spec"]["workflow_spec"] = workflow.to_dict()
    spec["flow_spec"].pop("calculation_spec", None)
    directory, d3, recipe = source_run.relaxation_location(spec)
    assert directory.startswith("/bmd-db/guest/flows/run_x/") and d3 is False and recipe == "custom"


@pytest.mark.parametrize(
    "job, monitor_args, message",
    [
        ("abc", None, "numeric SLURM job ID"),
        # Up to v1.11.0 (feb3628): "has not completed successfully" for any state but COMPLETED 0:0.
        ("4242", ("relaxed_energy", "RUNNING"), "has not ended"),
        ("4242", ("energy_only", "SUCCESS"), "is not the BMD standard r2SCAN relaxation"),
        # A PBE relaxation: test_a_pbe_relaxation_does_not_unlock (this case was
        # ``electronic_dos`` until spec PR 7 moved its relaxation to r2SCAN).
    ],
)
def test_phase_diagram_is_locked_otherwise(job, monitor_args, message):
    monitor = None
    if monitor_args is not None:
        spec = _relaxed_energy_spec(_cuau_l10(), monitor_args[0])
        monitor = _monitor(spec, monitor_args[1])
        if monitor_args[1] == "SUCCESS":
            assert source_run.unlocks_phase_diagram(spec) is False
    with pytest.raises(source_run.LockedError, match=message):
        source_run.load_source_run(job, monitor=monitor, read_text=lambda path: _poscar(_cuau_l10()),
                                   read_outcome=_converged)


def test_a_timed_out_job_with_a_converged_r2scan_relaxation_unlocks_marked_timeout():
    # Q3 (Lee Burton, 28 Dec 2026): a TIMEOUT job's converged r2SCAN relaxation
    # is on the hull, marked TIMEOUT. Up to v1.11.0 (feb3628) only COMPLETED 0:0 unlocked.
    spec = _relaxed_energy_spec(_cuau_l10())
    run = source_run.load_source_run("4242", monitor=_monitor(spec, "FAILURE", "TIMEOUT"),
                                     read_text=lambda path: _poscar(_cuau_l10()), read_outcome=_converged)
    assert run.job_state == "TIMEOUT" and run.formula == "CuAu"


@pytest.mark.parametrize(
    "outcome, message",
    [
        ({"status": "not_converged",
          "statement": "VASP did not converge this stage (ionic: NSW reached); no result is provided"},
         "Job 4242's r2SCAN relaxation: VASP did not converge this stage \\(ionic: NSW reached\\); no result is provided."),
        ({"status": "not_finished", "reason": "vasprun.xml not written"},
         "Job 4242's r2SCAN relaxation did not finish \\(vasprun.xml not written\\)"),
        ({"status": "not_assessed", "convergence_assessment": {"status": "not_assessed", "defect": True,
                                                               "reason": "converged_ionic not reported"}},
         "Convergence not assessed \\(BMD defect\\): converged_ionic not reported"),
    ],
)
def test_only_a_relaxation_vasp_converged_unlocks(outcome, message):
    spec = _relaxed_energy_spec(_cuau_l10())

    def never(path):
        raise AssertionError("no structure is read from a relaxation that gives no result")

    with pytest.raises(source_run.LockedError, match=message):
        source_run.load_source_run("4242", monitor=_monitor(spec, "FAILURE", "TIMEOUT"), read_text=never,
                                   read_outcome=lambda directory: outcome)


def test_unlocks_phase_diagram_is_false_without_a_record():
    assert source_run.unlocks_phase_diagram(None) is False
    assert source_run.unlocks_phase_diagram({}) is False


def test_a_job_without_a_bmd_record_is_locked():
    with pytest.raises(source_run.LockedError, match="no record"):
        source_run.load_source_run("4242", monitor=lambda job: {"status": "success", "summary": "UNKNOWN"})


# --- the group workflow ------------------------------------------------------------------


class MemoryLockStore(GroupStore):
    """The real store on a temporary root; a process-local lock (no fcntl on Windows)."""

    def locked(self):
        return contextlib.nullcontext()


@pytest.fixture
def store(tmp_path, monkeypatch):
    store = MemoryLockStore(tmp_path)
    store.groups_dir.mkdir(parents=True)
    monkeypatch.setattr(service, "_store", lambda given=None: given or store)
    return store


def _source(job_state="COMPLETED"):
    return source_run.SourceRun(
        job_id="4242",
        recipe="relaxed_energy",
        d3_in_relaxation=False,
        structure=_cuau_l10(),
        contcar_path="/bmd-db/guest/flows/run_x/relax_02/CONTCAR",
        run_dir="/bmd-db/guest/flows/run_x",
        job_state=job_state,
    )


def _mp_fetch(elements):
    return {
        "database_version": "2026.11.30",
        "candidates": [
            _candidate("mp-81", _fcc("Au", 4.08), 0.0, spacegroup="Fm-3m", calc_type="GGA Structure Optimization"),
            _candidate("mp-30", _fcc("Cu", 3.61), 0.0, spacegroup="Fm-3m", calc_type="r2SCAN Structure Optimization"),
            _candidate("mp-522", _cuau_l10(), 0.0, spacegroup="P4/mmm"),
            _candidate("mp-2258", _cu3au(), 0.004, spacegroup="Pm-3m"),
        ],
    }


def _mp_match(structure):
    return {"material_ids": ["mp-522"], "method": "mp-api MPRester.find_structure(allow_multiple_results=True)",
            "mp_api_version": "0.46.5", "emmet_core_version": "0.87.1",
            "tolerances": {"ltol": 0.2, "stol": 0.3, "angle_tol": 5.0}, "matcher": "fake"}


def _create(store, job_state="COMPLETED", **kwargs):
    return service.create_group("4242", store=store, load_source=lambda job: _source(job_state), mp_fetch=_mp_fetch,
                                mp_match=kwargs.pop("mp_match", _mp_match), **kwargs)


def test_create_group_builds_a_review_and_submits_nothing(store, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("creating a review never prepares or submits")

    monkeypatch.setattr("compute_api.execution.execute_attempt", never)
    group_id = _create(store)
    record = store.read(group_id)
    assert record["status"] == service.STATUS_REVIEW
    assert record["recipe_policy"] == POLICY
    keys = [m["key"] for m in record["members"]]
    assert keys == ["bmd", "mp01", "mp02", "mp03"]  # mp-522 replaced by the BMD compound
    assert record["materials_project"]["dropped_as_target"] == ["mp-522"]
    assert record["materials_project"]["database_version"] == "2026.11.30"
    assert record["materials_project"]["target_match"]["material_ids"] == ["mp-522"]
    assert record["materials_project"]["target_match"]["statement"] == "MP's structure search matched mp-522"
    assert record["materials_project"]["selection_policy"]["policy_version"] == 2
    assert "candidates_after_dedup" not in record["materials_project"]
    assert all("merged_ids" not in m["source"] for m in record["members"])
    for member in record["members"]:
        assert member["state"] == service.MEMBER_TO_CALCULATE, member["message"]
        assert member["plan"]["plan_digest"].startswith("sha256:")
        assert "spin_polarized" in member["plan"]["modifiers"]
        assert member["attempt_id"] == service.attempt_id_for(group_id, member["plan"]["structure_sha256"])
    bmd = record["members"][0]["source"]
    assert bmd["kind"] == "bmd_run" and bmd["d3_in_relaxation"] is False
    cu = next(m for m in record["members"] if m["source"].get("material_id") == "mp-30")
    assert cu["source"]["calc_type"] == "r2SCAN Structure Optimization"
    assert cu["source"]["energy_above_hull_ev_per_atom"] == 0.0


def test_create_group_refuses_without_mp_configuration(store, monkeypatch):
    monkeypatch.delenv("MP_API_KEY", raising=False)
    with pytest.raises(mp_source.MaterialsProjectNotConfigured):
        service.create_group("4242", store=store, load_source=lambda job: pytest.fail("not reached"), environ={})


def _fake_execute(calls):
    def execute(attempt_id, request):
        calls.append((attempt_id, request))
        return {"state": "submitted", "submission": {"job_id": str(9000 + len(calls))}}

    return execute


def _output_dir_for(member):
    return f"/bmd-db/guest/flows/pd_{member['key']}"


def test_submission_is_idempotent_and_uses_the_machine_api_request(store):
    group_id = _create(store)
    service.confirm_group(group_id, store=store)
    calls = []
    record = service.submit_group(group_id, store=store, execute=_fake_execute(calls), output_dir_for=_output_dir_for)
    assert record["status"] == service.STATUS_RUNNING
    assert len(calls) == 4
    attempt_id, request = calls[0]
    member = record["members"][0]
    assert attempt_id == member["attempt_id"] and member["job_id"] == "9001"
    assert request.plan.desired_output == "phase_diagram_static" and request.submit is True
    assert request.expected_plan_digest == member["plan"]["plan_digest"]
    assert request.plan.structure_text == member["plan"]["structure_text"]
    # Nothing left to submit: a second run submits nothing.
    store.update(group_id, lambda r: r.update(status=service.STATUS_SUBMITTING))
    service.submit_group(group_id, store=store, execute=_fake_execute(calls), output_dir_for=_output_dir_for)
    assert len(calls) == 4


def test_a_failed_submission_is_recorded_per_member(store):
    from compute_api.execution import ExecutionError

    group_id = _create(store)
    service.confirm_group(group_id, store=store)

    def execute(attempt_id, request):
        raise ExecutionError(409, "plan_digest_mismatch", "The resolved plan does not match expected_plan_digest.")

    record = service.submit_group(group_id, store=store, execute=execute, output_dir_for=_output_dir_for)
    assert {m["state"] for m in record["members"]} == {service.MEMBER_SUBMIT_FAILED}
    assert "plan_digest_mismatch" in record["members"][0]["message"]


def _static_outputs(member):
    per_atom_energies = {"CuAu": -4.5, "Cu": -4.0, "Au": -3.0, "Cu3Au": -4.0}
    composition = member["composition"]
    natoms = sum(composition.values())
    formula = member["formula"]
    per_atom = per_atom_energies[formula]
    lattice = Structure.from_str(member["plan"]["structure_text"], fmt="poscar").lattice
    return {
        "output_dir": member["output_dir"],
        "final_energy_ev": per_atom * natoms,
        "natoms": int(natoms),
        "composition": composition,
        "electronic_converged": True,
        "initial_lattice": lattice.matrix.tolist(),
        # The standard's POTCARs (v1.11.0, feb3628: the bare element symbol).
        "potcar_symbols": [f"PAW_PBE {bmd_potcar_symbol(el)} 06Sep2000" for el in composition],
        # MP24StaticMaker: r2SCAN, KSPACING 0.22, no KPOINTS file (v1.11.0: PBE at the 0.020 rule).
        "parameters": {"GGA": None, "METAGGA": "R2scan", "LHFCALC": False, "LDAU": None, "ISPIN": 2, "IVDW": None,
                       "LNONCOLLINEAR": formula == "Au" or None},
        "kpoints_file": False,
        "incar_kspacing": 0.22,
    }


def _run_to_completion(store, group_id, *, scheduler=None, outputs_for=None):
    service.confirm_group(group_id, store=store)
    service.submit_group(group_id, store=store, execute=_fake_execute([]), output_dir_for=_output_dir_for)

    def lookup(attempt_id):
        return {"submission": {"job_id": "9001"},
                "scheduler": scheduler or {"summary": "SUCCESS", "state": "COMPLETED", "terminal": True}}

    def read_outputs(output_dirs):
        record = store.read(group_id)
        by_dir = {m["output_dir"]: m for m in record["members"]}
        return {path: (outputs_for or _static_outputs)(by_dir[path]) for path in output_dirs}

    return service.refresh_group(group_id, store=store, lookup=lookup, read_outputs=read_outputs, output_dir_for=_output_dir_for)


def test_refresh_reads_finished_statics_and_builds_the_hull(store):
    group_id = _create(store)
    record = _run_to_completion(store, group_id)
    assert record["status"] == service.STATUS_COMPLETE
    hull = service.hull_for_group(record)
    assert hull["status"] == "ok", hull
    rows = {row["formula"]: row for row in hull["rows"]}
    # Every row carries the state its job ended in; the source's own job state
    # is in its label (Q3, 28 Dec 2026; v1.11.0, feb3628: "BMD job 4242").
    assert rows["CuAu"]["label"] == "BMD job 4242 (relaxation job ended COMPLETED)" and rows["CuAu"]["stable"]
    assert {row["job_state"] for row in hull["rows"]} == {"COMPLETED"}
    assert rows["CuAu"]["formation_energy_per_atom_ev"] == pytest.approx(-1.0)
    assert hull["excluded"] == [] and hull["not_finished"] == []


def test_converged_statics_of_timed_out_jobs_go_on_the_hull_marked_timeout(store):
    # Q3 (Lee Burton, 28 Dec 2026). Up to v1.11.0 (feb3628) a member whose job
    # did not end SUCCESS was not read and was listed as failed.
    group_id = _create(store, job_state="TIMEOUT")
    record = _run_to_completion(store, group_id,
                                scheduler={"summary": "FAILURE", "state": "TIMEOUT", "terminal": True})
    assert record["status"] == service.STATUS_COMPLETE
    assert {m["state"] for m in record["members"]} == {service.MEMBER_SUCCESS}
    hull = service.hull_for_group(record)
    assert hull["status"] == "ok"
    assert {row["job_state"] for row in hull["rows"]} == {"TIMEOUT"}
    assert {row["label"] for row in hull["rows"] if row["formula"] == "CuAu"} == {
        "BMD job 4242 (relaxation job ended TIMEOUT)"}


def test_a_static_vasp_did_not_converge_is_listed_with_the_statement_and_no_values(store):
    from phase_diagram.remote_read import NOT_CONVERGED_STATEMENT

    group_id = _create(store)

    def outputs_for(member):
        if member["formula"] == "Cu3Au":
            return {"output_dir": member["output_dir"], "not_converged": NOT_CONVERGED_STATEMENT}
        return _static_outputs(member)

    record = _run_to_completion(store, group_id, outputs_for=outputs_for)
    [cu3au] = [m for m in record["members"] if m["formula"] == "Cu3Au"]
    assert cu3au["state"] == service.MEMBER_FAILURE and cu3au["message"] == NOT_CONVERGED_STATEMENT
    assert "final_energy_ev" not in cu3au["outputs"]
    hull = service.hull_for_group(record)
    assert "Cu3Au" not in {row["formula"] for row in hull["rows"]}
    assert hull["not_finished"] == [
        {"label": cu3au["key"], "formula": "Cu3Au", "state": service.MEMBER_FAILURE, "message": NOT_CONVERGED_STATEMENT}]


def test_a_static_not_read_before_the_silence_limit_is_read_at_the_next_refresh(store):
    group_id = _create(store)

    def outputs_for(member):
        if member["formula"] == "Cu3Au":
            return {"output_dir": member["output_dir"], "not_parsed": "no output for 300 s"}
        return _static_outputs(member)

    record = _run_to_completion(store, group_id, outputs_for=outputs_for)
    [cu3au] = [m for m in record["members"] if m["formula"] == "Cu3Au"]
    assert cu3au["state"] == service.MEMBER_SUBMITTED and cu3au["outputs"] is None
    assert cu3au["message"] == "Not read yet (no output for 300 s); refresh again."
    assert record["status"] == service.STATUS_RUNNING


def test_a_plus_u_static_is_excluded_not_mixed(store):
    # v1.11.0 refused the hull as mixed GGA/GGA+U; under r2SCAN the +U run is
    # itself excluded, here the Cu endpoint, so the hull lacks that endpoint.
    group_id = _create(store)
    record = _run_to_completion(store, group_id)
    for member in record["members"]:
        if member["formula"] == "Cu":
            member["outputs"]["parameters"].update(LDAU=True, LDAUU=[3.0])
    hull = service.hull_for_group(record)
    assert hull["status"] == "missing_endpoints" and hull["missing_endpoints"] == ["Cu"]
    [excluded] = hull["excluded"]
    assert excluded["formula"] == "Cu" and excluded["reasons"] == [compatibility.REASON_DFT_U]


def _give_cu_another_potcar(record):
    # Cu without semicore p (the standard, MP24's table, is Cu_pv).
    for member in record["members"]:
        if member["formula"] == "Cu":
            member["outputs"]["potcar_symbols"] = ["PAW_PBE Cu 06Sep2000"]


def test_a_member_with_another_potcar_is_excluded_and_listed(store):
    # Item 7 (Lee Burton, 28 Dec 2026). History: up to v1.11.0 (feb3628) this was
    # test_a_group_with_mixed_potcars_builds_no_hull (status "mixed_treatments", no rows).
    group_id = _create(store)
    record = _run_to_completion(store, group_id)
    _give_cu_another_potcar(record)
    hull = service.hull_for_group(record)
    assert hull["status"] == "missing_endpoints" and hull["missing_endpoints"] == ["Cu"]
    [excluded] = hull["excluded"]
    assert excluded["formula"] == "Cu"
    assert excluded["reasons"] == ["POTCAR Cu for Cu, the standard is Cu_pv"]


def test_a_later_group_reuses_statics_of_the_same_mp_id_and_settings(store):
    """Policy 2 (28 Dec 2026): reuse only for the same MP material ID and settings_key; the BMD
    compound (no MP ID) is never reused. History: up to v1.11.0 (feb3628) every member, the BMD
    compound included, was reused on a StructureMatcher match."""

    first = _create(store)
    _run_to_completion(store, first)
    second = store.read(_create(store))
    states = {m["key"]: m["state"] for m in second["members"]}
    assert states.pop("bmd") == service.MEMBER_TO_CALCULATE
    assert set(states.values()) == {service.MEMBER_REUSE}
    earlier = {m["key"]: m for m in store.read(first)["members"]}
    for member in second["members"][1:]:
        assert member["reused_from"]["group_id"] == first
        assert member["reused_from"]["matched_on"] == {"material_id": member["source"]["material_id"],
                                                       "settings_key": member["plan"]["settings_key"]}
        assert earlier[member["reused_from"]["member_key"]]["source"]["material_id"] == member["source"]["material_id"]


def test_a_different_structure_with_the_same_mp_id_is_still_reused_and_another_id_is_not(store):
    """BMD does not look at structures for reuse: the MP ID and settings decide."""

    first = _create(store)
    _run_to_completion(store, first)

    def renumbered(elements):
        fetched = _mp_fetch(elements)
        fetched["candidates"][0].material_id = "mp-99999"  # Au under another ID
        return fetched

    second = store.read(service.create_group("4242", store=store, load_source=lambda job: _source(),
                                             mp_fetch=renumbered, mp_match=_mp_match))
    states = {m["source"].get("material_id"): m["state"] for m in second["members"][1:]}
    assert states.pop("mp-99999") == service.MEMBER_TO_CALCULATE
    assert set(states.values()) == {service.MEMBER_REUSE}


def test_a_failed_static_completes_the_group_without_it(store):
    group_id = _create(store)
    service.confirm_group(group_id, store=store)
    service.submit_group(group_id, store=store, execute=_fake_execute([]), output_dir_for=_output_dir_for)

    def lookup(attempt_id):
        return {"submission": {"job_id": "9001"}, "scheduler": {"summary": "FAILURE", "state": "FAILED", "terminal": True}}

    record = service.refresh_group(group_id, store=store, lookup=lookup, read_outputs=lambda dirs: {}, output_dir_for=_output_dir_for)
    assert record["status"] == service.STATUS_COMPLETE
    assert {m["state"] for m in record["members"]} == {service.MEMBER_FAILURE}
    # The ended job's static was looked for and not found (v1.11.0, feb3628: not read).
    assert {m["message"] for m in record["members"]} == {"The static's job ended without a readable result on POWER."}
    assert service.hull_for_group(record)["status"] == "empty"


# --- remote reader ---------------------------------------------------------------------------


class LocalRunner:
    def __init__(self):
        self.calls = []

    def connect(self, profile):
        pass

    def close(self):
        pass

    def run_python(self, source, *, python, env=None, check=False, timeout_s=None):
        self.calls.append(source)
        completed = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True, timeout=120)
        return RemoteCommandResult("python", completed.returncode, completed.stdout, completed.stderr)

    run_python_sections = RemoteRunner.run_python_sections


def test_statics_read_before_a_silence_are_kept_and_the_rest_listed(tmp_path, monkeypatch):
    # Audit items 10/11/26 (28 Dec 2026): one section per static; up to v1.11.0
    # (feb3628) a 300 s limit on the whole read and a 16 MiB output cap.
    monkeypatch.setattr("backend.remote_runtime.default_connection_profile", lambda: None)
    first, second = (tmp_path / "a").as_posix(), (tmp_path / "b").as_posix()

    class SilentAfterOne(LocalRunner):
        def run_python_sections(self, source, *, python, silence_timeout_s):
            assert silence_timeout_s == service.READ_SILENCE_S == 300
            command = self.run_python(source, python=python)
            end = "__BMD_RESULTS_SECTION_END__\n"
            stdout = command.stdout[: command.stdout.index(end) + len(end)]
            return RemoteCommandResult("python", -1, stdout, "", metadata={"silence_timeout": True})

    result = service.read_outputs_on_power([first, second], runner_factory=SilentAfterOne)
    assert result == {
        first: {"output_dir": first, "error": "no vasprun.xml"},
        second: {"output_dir": second, "not_parsed": "no output for 300 s"},
    }


def test_remote_read_runs_one_read_only_script(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.remote_runtime.default_connection_profile", lambda: None)
    runner = LocalRunner()
    result = service.read_outputs_on_power([tmp_path.as_posix()], runner_factory=lambda: runner)
    assert result == {tmp_path.as_posix(): {"output_dir": tmp_path.as_posix(), "error": "no vasprun.xml"}}
    assert len(runner.calls) == 1
    source = runner.calls[0]
    assert not re.search(r"open\([^)]*['\"][wa]['\"]", source)
    assert "os.remove" not in source and "shutil" not in source and "glob" not in source


def test_static_output_reader_feeds_the_compatibility_check(tmp_path, monkeypatch):
    import pymatgen.io.vasp as vasp_io

    from phase_diagram import remote_read

    structure = Structure(Lattice(CUBIC_4), ["Fe", "Fe", "O", "O"], [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])

    class StubVasprun:
        def __init__(self, path, **kwargs):
            assert kwargs["parse_potcar_file"] is False and kwargs["exception_on_bad_xml"] is True
            self.final_energy = -28.0
            self.final_structure = structure
            self.initial_structure = structure
            self.converged_electronic = True
            self.ionic_steps = [{}]
            self.atomic_symbols = ["Fe", "Fe", "O", "O"]
            self.potcar_symbols = ["PAW_PBE Fe_pv 02Aug2007", "PAW_PBE O 08Apr2002"]
            # vasprun's merged parameters carry VASP's defaults (KSPACING 0.5);
            # the INCAR is what MP24StaticMaker wrote.
            self.parameters = {"GGA": "--", "LHFCALC": False, "ISPIN": 2, "KSPACING": 0.5}
            self.incar = dict(StubVasprun.incar)

    monkeypatch.setattr(vasp_io, "Vasprun", StubVasprun)
    (tmp_path / "vasprun.xml").write_text("<modeling/>", encoding="utf-8")

    def read(incar):
        StubVasprun.incar = incar
        outputs = remote_read.read_static_outputs([str(tmp_path)])["outputs"][0]
        json.dumps(outputs, allow_nan=False)
        record = RunRecord(job_id="7", run_dir="/r7", recipe=POLICY, potcar_functional="PBE_64", outputs=outputs)
        return outputs, select_hull_runs([record])

    r2scan = {"METAGGA": "R2scan", "ENCUT": 680.0, "KSPACING": 0.22, "ISPIN": 2}
    outputs, (on_hull, _excluded) = read(r2scan)
    assert outputs["composition"] == {"Fe": 2.0, "O": 2.0}
    assert outputs["parameters"]["IVDW"] is None and outputs["parameters"]["ISPIN"] == 2
    assert outputs["kpoints_file"] is False and outputs["incar_kspacing"] == 0.22
    assert len(on_hull) == 1
    # +U is refused per run (v1.11.0: a PBE+U static passed the per-run checks).
    _outputs_u, (_on_hull, excluded) = read({**r2scan, "LDAU": True, "LDAUU": [5.3, 0.0]})
    assert excluded[0].reasons == [compatibility.REASON_DFT_U]

    # A static VASP did not converge gives the statement and no values (Lee
    # Burton, 28 Dec 2026; v1.11.0, feb3628, kept its values, excluded for SCF).
    original = StubVasprun.__init__

    def unconverged(self, path, **kwargs):
        original(self, path, **kwargs)
        self.converged_electronic = False

    monkeypatch.setattr(StubVasprun, "__init__", unconverged)
    outputs, _ = read(r2scan)
    assert outputs == {"output_dir": str(tmp_path), "not_converged": remote_read.NOT_CONVERGED_STATEMENT}

    # No readable verdict: the values, marked, and not on the hull.
    def unknown(self, path, **kwargs):
        original(self, path, **kwargs)
        self.converged_electronic = None

    monkeypatch.setattr(StubVasprun, "__init__", unknown)
    outputs, (on_hull, excluded) = read(r2scan)
    assert outputs["final_energy_ev"] == -28.0 and outputs["electronic_converged"] is None
    assert outputs["convergence_assessment"] == {
        "status": "not_assessed", "defect": True, "reason": "converged_electronic not reported"}
    assert on_hull == [] and excluded[0].reasons == ["Convergence not assessed (BMD defect): converged_electronic not reported"]
    monkeypatch.setattr(StubVasprun, "__init__", original)
    # No KSPACING in the INCAR: vasprun's default 0.5 is never taken for MP24's.
    outputs_default, (_on_hull, excluded) = read({"METAGGA": "R2scan", "ENCUT": 680.0, "ISPIN": 2})
    assert outputs_default["incar_kspacing"] is None and excluded[0].reasons == [REASON_KPOINTS]
    # A KPOINTS file sets the mesh: excluded.
    (tmp_path / "KPOINTS").write_text("Automatic\n0\nGamma\n4 4 4\n", encoding="utf-8")
    outputs_kpoints, (_on_hull, excluded) = read(r2scan)
    assert outputs_kpoints["kpoints_file"] is True and excluded[0].reasons == [REASON_KPOINTS]
    assert outputs_kpoints["kpoints_text"] == "Automatic\n0\nGamma\n4 4 4\n"
    # An explicit k-point list over 64 KiB is read whole (v1.11.0: left out of the record above 64 KiB).
    points = "".join(f"{i / 5000:.6f} 0.000000 0.000000 1\n" for i in range(5000))
    large = f"Explicit list\n5000\nReciprocal\n{points}"
    assert len(large.encode("utf-8")) > 64 * 1024
    (tmp_path / "KPOINTS").write_text(large, encoding="utf-8")
    outputs_large, (_on_hull, excluded) = read(r2scan)
    assert outputs_large["kpoints_text"] == large and excluded[0].reasons == [REASON_KPOINTS]
    assert not hasattr(remote_read, "MAX_KPOINTS_BYTES")


# --- pages and routes ----------------------------------------------------------------------------


@pytest.fixture
def client(store, monkeypatch):
    def no_remote(*args, **kwargs):
        raise AssertionError("no remote work in page tests")

    for name in ("monitor_job", "prepare_remote_submission", "submit_remote_workflow", "load_results_for_ended_job"):
        monkeypatch.setattr(main, name, no_remote)
    monkeypatch.setattr(service, "start_submission", lambda group_id, **kwargs: True)
    return TestClient(main.app)


def test_front_page_offers_phase_diagram(client):
    html = client.get("/").text
    assert 'data-front-page-choice="phase_diagram"' in html
    assert 'href="/phase-diagram"' in html
    assert "phase_diagram" not in main.STRUCTURE_FRONT_PAGE_OUTPUTS


def test_start_page_says_plainly_when_mp_is_not_configured(client, monkeypatch):
    monkeypatch.delenv("MP_API_KEY", raising=False)
    html = client.get("/phase-diagram?job_id=4242").text
    assert "data-phase-diagram-mp-unavailable" in html
    assert "not configured" in html
    assert re.search(r'<button type="submit" disabled>Review Phase Diagram', html)
    assert 'value="4242"' in html


def test_starting_without_mp_submits_nothing(client, monkeypatch):
    monkeypatch.delenv("MP_API_KEY", raising=False)
    response = client.post("/phase-diagram", data={"job_id": "4242"})
    assert response.status_code == 400
    assert "data-phase-diagram-error" in response.text and "not configured" in response.text
    assert "Nothing was submitted" in response.text


def test_a_failing_mp_request_never_shows_the_key(client, monkeypatch, caplog):
    monkeypatch.setenv("MP_API_KEY", SECRET)
    monkeypatch.setattr(mp_source, "configuration_problem", lambda environ=None: None)
    monkeypatch.setattr(source_run, "load_source_run", lambda job: _source())
    monkeypatch.setattr(service, "load_source_run", lambda job: _source())

    def failing(elements):
        raise ConnectionError(f"refused for {SECRET}")

    monkeypatch.setattr(mp_source, "_mp_api_fetch", failing)
    with caplog.at_level(logging.DEBUG):
        response = client.post("/phase-diagram", data={"job_id": "4242"})
    assert response.status_code == 400
    assert "The Materials Project request failed (ConnectionError)" in response.text
    assert SECRET not in response.text and SECRET not in caplog.text


def test_a_locked_job_is_explained(client, monkeypatch):
    monkeypatch.setattr(mp_source, "configuration_problem", lambda environ=None: None)

    def locked(job):
        raise source_run.LockedError("Job 4242 has not ended (state: RUNNING), so Phase diagram is locked.",
                                     source_run.UNLOCK_SUGGESTION)

    monkeypatch.setattr(service, "load_source_run", locked)
    response = client.post("/phase-diagram", data={"job_id": "4242"})
    assert response.status_code == 400 and "is locked" in response.text and "Relaxed Energy" in response.text


def test_review_page_shows_members_cost_and_confirmation(client, store):
    group_id = _create(store)
    html = client.get(f"/phase-diagram/{group_id}").text
    assert 'data-phase-diagram-status="review"' in html
    assert html.count("data-phase-diagram-member=") == 4
    assert "BMD job 4242 (relaxed_energy), relaxed without DFT-D3" in html
    assert "MP geometry calc type: r2SCAN Structure Optimization" in html
    assert "MP geometry functional: r2SCAN" in html and "MP geometry functional: GGA" in html
    assert "Spin Polarised" in html
    assert "data-phase-diagram-cost" in html and "4 new statics" in html
    assert f'action="/phase-diagram/{group_id}/confirm"' in html
    assert "data-phase-diagram-gas-label" not in html


def test_review_page_states_mp_matching_and_still_reads_policy_1_groups(client, store):
    group_id = _create(store)
    html = client.get(f"/phase-diagram/{group_id}").text
    assert "MP's material IDs as MP returns them (no merging by BMD)" in html
    assert "mp-api 0.46.5, find_structure; ltol 0.2, stol 0.3, angle_tol 5.0°" in html
    assert "<span data-phase-diagram-target-match>MP&#39;s structure search matched mp-522</span>" in html

    def as_policy_1(record):  # a group recorded up to v1.11.0 (feb3628)
        mp = record["materials_project"]
        mp.pop("selection_policy")
        mp.pop("target_match")
        mp["candidates_after_dedup"] = 4
        record["members"][1]["source"]["merged_ids"] = ["mp-2"]

    store.update(group_id, as_policy_1)
    old = client.get(f"/phase-diagram/{group_id}").text
    assert "4 after removing duplicates" in old and "duplicates merged: mp-2" in old
    assert "data-phase-diagram-target-match" not in old


def test_confirm_then_refresh_routes(client, store):
    group_id = _create(store)
    response = client.post(f"/phase-diagram/{group_id}/confirm", follow_redirects=False)
    assert response.status_code == 303
    assert store.read(group_id)["status"] == service.STATUS_SUBMITTING
    again = client.post(f"/phase-diagram/{group_id}/confirm")
    assert again.status_code == 409


def test_cancel_route(client, store):
    group_id = _create(store)
    assert client.post(f"/phase-diagram/{group_id}/cancel", follow_redirects=False).status_code == 303
    assert store.read(group_id)["status"] == service.STATUS_CANCELLED


def test_complete_page_shows_the_hull(client, store):
    group_id = _create(store)
    _run_to_completion(store, group_id)
    html = client.get(f"/phase-diagram/{group_id}").text
    assert 'data-phase-diagram-section="hull"' in html
    assert "Stable phases:" in html and "data-phase-diagram-figure" in html
    assert "data-phase-diagram-plot-caption" in html
    assert "Phases more than 0.2 eV/atom above the hull are listed in the table but not plotted." in html
    # Recipe policy 2 (v1.11.0: "Spin-polarised PBE single points on BMD-relaxed (possibly PBE-D3) or
    # MP-relaxed geometries").
    assert "Spin-polarised r2SCAN single points on BMD r2SCAN-relaxed or MP-relaxed geometries" in html


def test_complete_page_lists_a_run_with_another_potcar_as_excluded(client, store):
    # Item 7. History: up to v1.11.0 (feb3628) this was
    # test_complete_page_explains_a_refused_hull ("No hull is built: these statics cannot
    # share one diagram.", data-phase-diagram-mixed, "Not built").
    group_id = _create(store)
    _run_to_completion(store, group_id)
    store.update(group_id, _give_cu_another_potcar)
    html = client.get(f"/phase-diagram/{group_id}").text
    assert "data-phase-diagram-mixed" not in html and "Not built" not in html
    assert "POTCAR Cu for Cu, the standard is Cu_pv" in html
    assert "data-phase-diagram-missing" in html
    # Audit item 27: the compatible statics are still listed, with empty hull columns.
    assert "The compatible statics are listed with their energies" in html
    assert "data-phase-diagram-table" in html and "data-phase-diagram-row=" in html
    assert "data-phase-diagram-stable" not in html


def test_gas_label_on_diagrams_with_a_gas_element(store):
    group_id = _create(store)
    store.update(group_id, lambda r: r.update(elements=["Cu", "O"]))
    context = page.group_context(store.read(group_id))
    assert context["gas_label"] is True
    assert "0.05" not in service.GAS_LABEL and "eV" not in service.GAS_LABEL
    # r2SCAN spec section 5: facts only until a statement about r2SCAN's gas
    # binding has a verified citation (v1.11.0: "PBE O2 overbinding").
    assert service.GAS_LABEL.startswith("r2SCAN single points, no corrections.")
    assert "PBE" not in service.GAS_LABEL and "overbind" not in service.GAS_LABEL


def test_unknown_group_is_404(client):
    assert client.get("/phase-diagram/00000000-0000-4000-8000-000000000000").status_code == 404


def test_the_relaxed_structure_is_read_whole(monkeypatch):
    """R18 (28 Dec 2026): CONTCAR is read whole; up to v1.11.0 (feb3628) the read stopped at 4 MiB."""

    import backend.remote_runtime as remote_runtime
    from phase_diagram import source_run

    text = "x" * (4 * 1024 * 1024 + 1)

    class Runner:
        def is_file(self, path):
            return True

        def read_text(self, path, **kwargs):
            assert kwargs == {}
            return text

    @contextlib.contextmanager
    def connected(**kwargs):
        yield Runner()

    monkeypatch.setattr(remote_runtime, "connected_remote_runner", connected)
    monkeypatch.setattr(remote_runtime, "default_connection_profile", lambda: None)
    assert source_run._read_remote_text("/run/stage_01/CONTCAR") == text
