"""Phase diagram, first release: review, submission, tracking and hull.

No test reaches POWER or the Materials Project: the source run, the MP query,
the machine-API execution, the attempt lookup and the remote read are all
replaced by stand-ins; planning uses BMD Compute's real planner.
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
from backend.monitoring import RESUMED_SUBMISSION_SPEC_KEY
from backend.remote import RemoteCommandResult
from phase_diagram import compatibility, mp_source, page, planning, selection, service, source_run
from phase_diagram.compatibility import (
    HULL_REQUIRED_STATIC_KPOINT_RULES,
    REASON_KPOINTS_OLD,
    REASON_KPOINTS_OVERRIDDEN,
    RunRecord,
    rule_mesh,
    select_hull_runs,
    static_kpoint_rule_reason,
    treatment_conflicts,
)
from phase_diagram.groups import GroupStore
from phase_diagram.hull import HullEntry, build_hull, plot_figure
from phase_diagram.mp_source import Candidate

RULE = "bmd_compute.static_kpoints/1"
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


# --- static k-point rule -------------------------------------------------------------


def _kpoints_text(mesh, comment=f"{RULE}: Gamma-centred, N_i = ceil(|b_i| / 0.02 1/A)", style="Gamma"):
    return f"{comment}\n0\n{style}\n{mesh[0]} {mesh[1]} {mesh[2]}\n"


def test_rule_mesh_is_ceil_of_reciprocal_length_over_spacing():
    assert rule_mesh(CUBIC_4, 0.020) == (13, 13, 13)
    assert rule_mesh([[5, 0, 0], [0, 5, 0], [0, 0, 5]], 0.020) == (10, 10, 10)


def test_required_rules_are_one_constant_with_the_0020_spacing():
    assert HULL_REQUIRED_STATIC_KPOINT_RULES == {RULE: 0.020}
    assert planning.REQUIRED_STATIC_KPOINT_RULE == RULE


def test_kpoints_following_the_rule_pass():
    assert static_kpoint_rule_reason(_kpoints_text((13, 13, 13)), CUBIC_4) is None


@pytest.mark.parametrize("text", [None, "", "pymatgen with grid density = 64 / number of atoms\n0\nGamma\n4 4 4\n"])
def test_older_or_missing_meshes_predate_the_standard(text):
    assert static_kpoint_rule_reason(text, CUBIC_4) == REASON_KPOINTS_OLD


@pytest.mark.parametrize(
    "text",
    [_kpoints_text((12, 13, 13)), _kpoints_text((1, 1, 1)), _kpoints_text((13, 13, 13), style="Monkhorst-Pack")],
)
def test_overridden_meshes_are_excluded(text):
    assert static_kpoint_rule_reason(text, CUBIC_4) == REASON_KPOINTS_OVERRIDDEN


# --- compatibility -----------------------------------------------------------------


def _outputs(composition, energy, *, potcars=None, u=None, kpoints=None, converged=True, ispin=2, ivdw=None,
             noncollinear=None):
    elements = list(composition)
    potcars = potcars or [f"PAW_PBE {el} 06Sep2000" for el in elements]
    parameters = {"GGA": "--", "METAGGA": None, "LHFCALC": False, "LDAU": bool(u), "ISPIN": ispin, "IVDW": ivdw}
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
        "kpoints_text": _kpoints_text((13, 13, 13)) if kpoints is None else kpoints,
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
        _record(5, {"Cu": 1}, -4.0, kpoints="Automatic mesh\n0\nGamma\n4 4 4\n"),
        RunRecord(job_id="6", run_dir="/r6", recipe=POLICY, potcar_functional="PBE_64", outputs={"error": "no vasprun.xml"}),
        _record(7, {"Cu": 1}, -4.0, ivdw=12),
        _record(8, {"Cu": 1}, -4.0, ispin=1),
    ]
    records[0].outputs["parameters"]["METAGGA"] = "R2SCAN"
    on_hull, excluded = select_hull_runs(records)
    assert on_hull == []
    reasons = {record.job_id: record.reasons for record in excluded}
    assert compatibility.REASON_FUNCTIONAL in reasons["1"]
    assert reasons["2"] == [compatibility.REASON_RECIPE]
    assert compatibility.REASON_POTCAR_SET in reasons["3"]
    assert compatibility.REASON_SCF in reasons["4"]
    assert reasons["5"] == [REASON_KPOINTS_OLD]
    assert reasons["6"][0].startswith(compatibility.REASON_UNFINISHED)
    assert reasons["7"] == [compatibility.REASON_DISPERSION]
    assert reasons["8"] == [compatibility.REASON_SPIN]


def test_a_noncollinear_soc_static_counts_as_spin_polarised():
    on_hull, excluded = select_hull_runs([_record(1, {"Au": 1}, -3.0, ispin=1, noncollinear=True)])
    assert excluded == [] and len(on_hull) == 1


def _fe_o(*, metal_majority):
    """Fe-O statics as the PBE(+U) service makes them: Fe metal without +U, oxides with MP's 5.3 eV."""

    records = [
        _record(1, {"Fe": 2}, -16.0),
        _record(2, {"Fe": 4, "O": 6}, -60.0, u={"Fe": 5.3}),
        _record(3, {"O": 2}, -9.8),
    ]
    if metal_majority:
        records += [_record(4, {"Fe": 4}, -31.8), _record(5, {"Fe": 2}, -15.9)]
    else:
        records += [_record(4, {"Fe": 1, "O": 1}, -14.0, u={"Fe": 5.3}),
                    _record(5, {"Fe": 3, "O": 4}, -50.0, u={"Fe": 5.3})]
    return records


@pytest.mark.parametrize("metal_majority", [True, False], ids=["metal_majority", "oxide_majority"])
def test_gga_and_gga_plus_u_are_refused_not_dropped(metal_majority):
    records = _fe_o(metal_majority=metal_majority)
    on_hull, excluded = select_hull_runs(records)
    # Nothing is dropped for its +U value: every run passes the per-run checks.
    assert excluded == [] and len(on_hull) == 5
    conflicts = treatment_conflicts(on_hull)
    assert [(c["element"], c["kind"]) for c in conflicts] == [("Fe", compatibility.CONFLICT_DFT_U)]
    groups = {value: sorted(r.job_id for r in runs) for value, runs in conflicts[0]["groups"].items()}
    if metal_majority:
        assert groups == {"0 eV": ["1", "4", "5"], "5.3 eV": ["2"]}
    else:
        assert groups == {"0 eV": ["1"], "5.3 eV": ["2", "4", "5"]}
    message = compatibility.conflict_message(conflicts[0])
    assert message.startswith("Fe: the statics use different +U values (0 eV: ")
    assert "5.3 eV: " in message and "no hull is built" in message and "no correction scheme" in message


def test_one_u_value_per_element_is_compatible():
    records = [r for r in _fe_o(metal_majority=False) if r.job_id != "1"]
    on_hull, _ = select_hull_runs(records)
    assert treatment_conflicts(on_hull) == []


def test_an_unreadable_u_value_is_a_per_run_reason():
    record = _record(1, {"Fe": 1, "O": 1}, -14.0, u={"Fe": 5.3})
    record.outputs["parameters"]["LDAUU"] = ["x", 0.0]
    _on_hull, excluded = select_hull_runs([record])
    assert compatibility.REASON_U_UNREADABLE in excluded[0].reasons


def test_one_potcar_per_element():
    records = [
        _record(1, {"Cu": 1}, -4.0, potcars=["PAW_PBE Cu_pv 06Sep2000"]),
        _record(2, {"Cu": 1}, -4.0),
        _record(3, {"Cu": 2}, -8.0),
    ]
    on_hull, excluded = select_hull_runs(records)
    assert excluded == []
    conflicts = treatment_conflicts(on_hull)
    assert [(c["element"], c["kind"]) for c in conflicts] == [("Cu", compatibility.CONFLICT_POTCAR)]
    assert compatibility.conflict_message(conflicts[0]) == (
        "Cu: the statics use different POTCARs (Cu: 2, 3; Cu_pv: 1). Energies from different PAW datasets "
        "are not comparable, so no hull is built."
    )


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


def test_missing_endpoint_draws_no_diagram():
    payload = build_hull(("Cu", "Au"), [e for e in _binary_entries() if e.entry_id != "b"])
    assert payload["status"] == "missing_endpoints" and payload["missing_endpoints"] == ["Au"]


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


def test_duplicates_are_merged_keeping_the_lowest():
    cu_a, cu_b = _fcc("Cu", 3.61), _fcc("Cu", 3.62)
    chosen = selection.deduplicate([_candidate("mp-2", cu_b, 0.001), _candidate("mp-30", cu_a, 0.0)])
    assert [c.material_id for c in chosen] == ["mp-30"] and chosen[0].merged_ids == ["mp-2"]


def test_ranking_limit_and_cutoff(monkeypatch):
    monkeypatch.setattr(selection, "deduplicate", lambda candidates: sorted(candidates, key=selection.rank_key))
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
    result = selection.select_phases(("Au", "Cu"), candidates, target_structure=_cuau_l10())
    assert [c.material_id for c in result.dropped_as_target] == ["mp-522"]
    assert "mp-2258" in {c.material_id for c in result.selected}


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


def _monitor(spec, summary="SUCCESS"):
    def monitor(job_id):
        return {
            "status": "success",
            "summary": summary,
            "slurm_state": "COMPLETED" if summary == "SUCCESS" else "RUNNING",
            "exit_code": "0:0",
            "job_id": job_id,
            RESUMED_SUBMISSION_SPEC_KEY: spec,
        }

    return monitor


def _poscar(structure):
    from pymatgen.io.vasp import Poscar

    return Poscar(structure).get_str()


def test_a_finished_relaxation_unlocks_with_its_relaxed_structure():
    # BMD standard 3: the PBE BMD Standard Geometry Relaxation is the HSE06
    # DOS's until spec PR 5 (v1.11.0 used Relaxed Energy, now r2SCAN).
    spec = _relaxed_energy_spec(_cuau_l10(), "electronic_dos")
    read = []
    run = source_run.load_source_run(
        "4242", monitor=_monitor(spec), read_text=lambda path: read.append(path) or _poscar(_cuau_l10())
    )
    assert run.elements == ("Au", "Cu") and run.formula == "CuAu"
    assert run.d3_in_relaxation is False and run.recipe == "electronic_dos"
    assert read == [run.contcar_path] and run.contcar_path.endswith("/CONTCAR")
    assert run.contcar_path.startswith("/bmd-db/guest/flows/run_x/")


@pytest.mark.parametrize(
    "job, monitor_args, message",
    [
        ("abc", None, "numeric SLURM job ID"),
        ("4242", ("relaxed_energy", "RUNNING"), "has not completed successfully"),
        ("4242", ("energy_only", "SUCCESS"), "did not use the BMD Standard Geometry Relaxation"),
        # The r2SCAN standard does not unlock the PBE phase-diagram static (until spec PR 5).
        ("4242", ("relaxed_energy", "SUCCESS"), "did not use the BMD Standard Geometry Relaxation"),
    ],
)
def test_phase_diagram_is_locked_otherwise(job, monitor_args, message):
    monitor = None
    if monitor_args is not None:
        monitor = _monitor(_relaxed_energy_spec(_cuau_l10(), monitor_args[0]), monitor_args[1])
    with pytest.raises(source_run.LockedError, match=message):
        source_run.load_source_run(job, monitor=monitor, read_text=lambda path: _poscar(_cuau_l10()))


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


def _source():
    return source_run.SourceRun(
        job_id="4242",
        recipe="relaxed_energy",
        d3_in_relaxation=False,
        structure=_cuau_l10(),
        contcar_path="/bmd-db/guest/flows/run_x/relax_02/CONTCAR",
        run_dir="/bmd-db/guest/flows/run_x",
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


def _create(store, **kwargs):
    return service.create_group("4242", store=store, load_source=lambda job: _source(), mp_fetch=_mp_fetch, **kwargs)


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
    mesh = rule_mesh(lattice.matrix.tolist(), 0.020)
    return {
        "output_dir": member["output_dir"],
        "final_energy_ev": per_atom * natoms,
        "natoms": int(natoms),
        "composition": composition,
        "electronic_converged": True,
        "initial_lattice": lattice.matrix.tolist(),
        "potcar_symbols": [f"PAW_PBE {el} 06Sep2000" for el in composition],
        "parameters": {"GGA": "--", "LHFCALC": False, "LDAU": False, "ISPIN": 2, "IVDW": None,
                       "LNONCOLLINEAR": formula == "Au" or None},
        "kpoints_text": _kpoints_text(mesh),
    }


def _run_to_completion(store, group_id):
    service.confirm_group(group_id, store=store)
    service.submit_group(group_id, store=store, execute=_fake_execute([]), output_dir_for=_output_dir_for)

    def lookup(attempt_id):
        return {"submission": {"job_id": "9001"}, "scheduler": {"summary": "SUCCESS", "state": "COMPLETED", "terminal": True}}

    def read_outputs(output_dirs):
        record = store.read(group_id)
        by_dir = {m["output_dir"]: m for m in record["members"]}
        return {path: _static_outputs(by_dir[path]) for path in output_dirs}

    return service.refresh_group(group_id, store=store, lookup=lookup, read_outputs=read_outputs, output_dir_for=_output_dir_for)


def test_refresh_reads_finished_statics_and_builds_the_hull(store):
    group_id = _create(store)
    record = _run_to_completion(store, group_id)
    assert record["status"] == service.STATUS_COMPLETE
    hull = service.hull_for_group(record)
    assert hull["status"] == "ok", hull
    rows = {row["formula"]: row for row in hull["rows"]}
    assert rows["CuAu"]["label"] == "BMD job 4242" and rows["CuAu"]["stable"]
    assert rows["CuAu"]["formation_energy_per_atom_ev"] == pytest.approx(-1.0)
    assert hull["excluded"] == [] and hull["not_finished"] == []


def test_a_group_with_mixed_u_values_builds_no_hull(store):
    group_id = _create(store)
    record = _run_to_completion(store, group_id)
    for member in record["members"]:
        if member["formula"] == "Cu":
            member["outputs"]["parameters"].update(LDAU=True, LDAUU=[3.0])
    hull = service.hull_for_group(record)
    assert hull["status"] == "mixed_treatments"
    assert hull["rows"] == [] and hull["stable"] == [] and hull["excluded"] == []
    [message] = hull["conflicts"]
    assert message.startswith("Cu: the statics use different +U values (0 eV: ")
    assert "3 eV: Cu (" in message and "BMD job 4242" in message


def test_a_later_group_reuses_matching_statics(store):
    first = _create(store)
    _run_to_completion(store, first)
    second = store.read(_create(store))
    states = {m["formula"]: m["state"] for m in second["members"]}
    assert set(states.values()) == {service.MEMBER_REUSE}
    reused = second["members"][0]
    assert reused["reused_from"]["group_id"] == first
    assert reused["output_dir"] == "/bmd-db/guest/flows/pd_bmd"


def test_a_failed_static_completes_the_group_without_it(store):
    group_id = _create(store)
    service.confirm_group(group_id, store=store)
    service.submit_group(group_id, store=store, execute=_fake_execute([]), output_dir_for=_output_dir_for)

    def lookup(attempt_id):
        return {"submission": {"job_id": "9001"}, "scheduler": {"summary": "FAILURE", "state": "FAILED", "terminal": True}}

    record = service.refresh_group(group_id, store=store, lookup=lookup, read_outputs=lambda dirs: {}, output_dir_for=_output_dir_for)
    assert record["status"] == service.STATUS_COMPLETE
    assert {m["state"] for m in record["members"]} == {service.MEMBER_FAILURE}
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
            self.parameters = {"GGA": "--", "LHFCALC": False, "ISPIN": 2}
            self.incar = {"LDAU": True, "LDAUU": [5.3, 0.0], "ENCUT": 520.0}

    monkeypatch.setattr(vasp_io, "Vasprun", StubVasprun)
    (tmp_path / "vasprun.xml").write_text("<modeling/>", encoding="utf-8")
    (tmp_path / "KPOINTS").write_text(_kpoints_text((13, 13, 13)), encoding="utf-8")

    outputs = remote_read.read_static_outputs([str(tmp_path)])["outputs"][0]
    assert outputs["composition"] == {"Fe": 2.0, "O": 2.0}
    assert outputs["parameters"]["IVDW"] is None and outputs["parameters"]["ISPIN"] == 2
    json.dumps(outputs, allow_nan=False)
    record = RunRecord(job_id="7", run_dir="/r7", recipe=POLICY, potcar_functional="PBE_64", outputs=outputs)
    on_hull, _ = select_hull_runs([record])
    assert on_hull == [record]


# --- pages and routes ----------------------------------------------------------------------------


@pytest.fixture
def client(store, monkeypatch):
    def no_remote(*args, **kwargs):
        raise AssertionError("no remote work in page tests")

    for name in ("monitor_job", "prepare_remote_submission", "submit_remote_workflow", "load_results_for_completed_job"):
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
        raise source_run.LockedError("Job 4242 has not completed successfully (state: RUNNING), so Phase diagram is locked.",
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
    assert "Spin Polarised" in html
    assert "data-phase-diagram-cost" in html and "4 new statics" in html
    assert f'action="/phase-diagram/{group_id}/confirm"' in html
    assert "data-phase-diagram-gas-label" not in html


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
    assert "Spin-polarised PBE single points on BMD-relaxed (possibly PBE-D3) or MP-relaxed geometries" in html


def test_complete_page_explains_a_refused_hull(client, store):
    group_id = _create(store)
    _run_to_completion(store, group_id)

    def give_cu_a_u(record):
        for member in record["members"]:
            if member["formula"] == "Cu":
                member["outputs"]["parameters"].update(LDAU=True, LDAUU=[3.0])

    store.update(group_id, give_cu_a_u)
    html = client.get(f"/phase-diagram/{group_id}").text
    assert "data-phase-diagram-mixed" in html and "Not built" in html
    assert "No hull is built: these statics cannot share one diagram." in html
    assert "Cu: the statics use different +U values" in html
    assert "data-phase-diagram-figure" not in html and "Stable phases:" not in html


def test_gas_label_on_diagrams_with_a_gas_element(store):
    group_id = _create(store)
    store.update(group_id, lambda r: r.update(elements=["Cu", "O"]))
    context = page.group_context(store.read(group_id))
    assert context["gas_label"] is True
    assert "0.05" not in service.GAS_LABEL and "eV" not in service.GAS_LABEL


def test_unknown_group_is_404(client):
    assert client.get("/phase-diagram/00000000-0000-4000-8000-000000000000").status_code == 404
