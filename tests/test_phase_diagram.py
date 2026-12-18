"""Phase diagram page: analysis of finished BMD calculations; never submits."""

from __future__ import annotations

import json
import re
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

import main
from backend.calculations.registry import desired_output_workflow_spec
from phase_diagram import collector, compatibility, page
from phase_diagram.compatibility import (
    HULL_REQUIRED_STATIC_KPOINT_RULES,
    REASON_KPOINTS_OLD,
    REASON_KPOINTS_OVERRIDDEN,
    RunRecord,
    rule_mesh,
    select_hull_runs,
    static_kpoint_rule_reason,
)
from phase_diagram.hull import HullEntry, build_hull, plot_figure
from phase_diagram.mp_reference import MaterialsProjectUnavailable, materials_project_entries
from backend.remote import RemoteCommandResult

RULE = "bmd_compute.static_kpoints/1"
CUBIC_4 = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]


# --- chemical system input ---------------------------------------------------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("Li-Fe-O", ("Li", "Fe", "O")),
        ("o fe li", ("Li", "Fe", "O")),
        ("Li,Fe,O", ("Li", "Fe", "O")),
        ("LiFeO2", ("Li", "Fe", "O")),
        ("Cu-Au", ("Cu", "Au")),
        ("Au", ("Au",)),
        ("Fe2O3", ("Fe", "O")),
    ],
)
def test_parse_chemical_system(text, expected):
    assert page.parse_chemical_system(text) == expected


@pytest.mark.parametrize("text", ["", "   ", "Li-Xx", "Li-Fe-O-S-P", "12$", "li fe o x"])
def test_parse_chemical_system_rejects(text):
    with pytest.raises(page.ChemicalSystemError):
        page.parse_chemical_system(text)


# --- static k-point rule ------------------------------------------------------

def _kpoints_text(mesh, comment=f"{RULE}: Gamma-centred, N_i = ceil(|b_i| / 0.02 1/A)", style="Gamma"):
    return f"{comment}\n0\n{style}\n{mesh[0]} {mesh[1]} {mesh[2]}\n"


def test_rule_mesh_is_ceil_of_reciprocal_length_over_spacing():
    # |b| = 1/4 = 0.25 1/A -> 0.25 / 0.020 = 12.5 -> 13
    assert rule_mesh(CUBIC_4, 0.020) == (13, 13, 13)
    # exactly integral: |b| = 0.2 -> 10, not 11
    assert rule_mesh([[5, 0, 0], [0, 5, 0], [0, 0, 5]], 0.020) == (10, 10, 10)


def test_required_rules_are_one_constant_with_the_0020_spacing():
    assert HULL_REQUIRED_STATIC_KPOINT_RULES == {RULE: 0.020}


def test_kpoints_following_the_rule_pass():
    assert static_kpoint_rule_reason(_kpoints_text((13, 13, 13)), CUBIC_4) is None


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        # the earlier pymatgen reciprocal density 64 KPOINTS (no rule record)
        "pymatgen with grid density = 64 / number of atoms\n0\nGamma\n4 4 4\n",
    ],
)
def test_older_or_missing_meshes_predate_the_standard(text):
    assert static_kpoint_rule_reason(text, CUBIC_4) == REASON_KPOINTS_OLD


@pytest.mark.parametrize(
    "text",
    [
        _kpoints_text((12, 13, 13)),  # explicit user mesh with the rule's comment
        _kpoints_text((1, 1, 1)),  # Gamma-only modifier
        _kpoints_text((13, 13, 13), style="Monkhorst-Pack"),
    ],
)
def test_overridden_meshes_are_excluded(text):
    assert static_kpoint_rule_reason(text, CUBIC_4) == REASON_KPOINTS_OVERRIDDEN


# --- compatibility ------------------------------------------------------------

def _outputs(composition, energy, *, potcars=None, u=None, kpoints=None, converged=True):
    elements = list(composition)
    potcars = potcars or [f"PAW_PBE {el} 06Sep2000" for el in elements]
    parameters = {"GGA": "--", "METAGGA": None, "LHFCALC": False, "LDAU": bool(u)}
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
    recipe = kwargs.pop("recipe", "relaxed_energy")
    functional = kwargs.pop("potcar_functional", "PBE_64")
    return RunRecord(
        job_id=str(job),
        run_dir=f"/bmd-db/guest/flows/run_{job}",
        recipe=recipe,
        potcar_functional=functional,
        output_dir=f"/bmd-db/guest/flows/run_{job}/stage_03",
        outputs=_outputs(composition, energy, **kwargs),
    )


def test_each_per_run_requirement_excludes_with_its_reason():
    records = [
        _record(1, {"Cu": 1}, -4.0),
        _record(2, {"Cu": 1}, -4.0, recipe="phonons"),
        _record(3, {"Cu": 1}, -4.0, potcar_functional="PBE_54"),
        _record(4, {"Cu": 1}, -4.0, converged=False),
        _record(5, {"Cu": 1}, -4.0, kpoints="Automatic mesh\n0\nGamma\n4 4 4\n"),
        RunRecord(job_id="6", run_dir="/r6", recipe="relaxed_energy", potcar_functional="PBE_64",
                  outputs={"error": "no vasprun.xml"}),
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


def test_gga_and_gga_plus_u_are_not_mixed():
    records = [
        _record(1, {"Fe": 2}, -16.0),  # metallic Fe: no +U
        _record(2, {"Fe": 4, "O": 6}, -60.0, u={"Fe": 5.3}),
        _record(3, {"Fe": 1, "O": 1}, -14.0, u={"Fe": 5.3}),
        _record(4, {"O": 2}, -9.8),
    ]
    on_hull, excluded = select_hull_runs(records)
    assert {r.job_id for r in on_hull} == {"2", "3", "4"}
    assert [r.job_id for r in excluded] == ["1"]
    assert "Fe +U = 0 eV differs from the 5.3 eV" in excluded[0].reasons[0]


def test_one_potcar_per_element():
    records = [
        _record(1, {"Cu": 1}, -4.0, potcars=["PAW_PBE Cu_pv 06Sep2000"]),
        _record(2, {"Cu": 1}, -4.0),
        _record(3, {"Cu": 2}, -8.0),
    ]
    on_hull, excluded = select_hull_runs(records)
    assert [r.job_id for r in excluded] == ["1"]
    assert "Cu POTCAR Cu_pv differs from Cu" in excluded[0].reasons[0]


# --- hull ---------------------------------------------------------------------

def _binary_entries():
    return [
        HullEntry("a", {"Cu": 1}, -4.0),
        HullEntry("b", {"Au": 1}, -3.0),
        HullEntry("ab", {"Cu": 1, "Au": 1}, -9.0),  # -4.5/atom; formation -1.0 eV/atom
        HullEntry("a3b", {"Cu": 3, "Au": 1}, -16.0),  # -4.0/atom; hull at x=0.25 is -0.5 -> 0.25 above
    ]


def test_hull_energies_and_stability():
    payload = build_hull(("Cu", "Au"), _binary_entries())
    assert payload["status"] == "ok"
    rows = {row["entry_id"]: row for row in payload["rows"]}
    assert rows["ab"]["stable"] and rows["ab"]["e_above_hull_mev"] == 0.0
    assert rows["ab"]["formation_energy_per_atom_ev"] == pytest.approx(-1.0)
    assert not rows["a3b"]["stable"]
    assert rows["a3b"]["formation_energy_per_atom_ev"] == pytest.approx(-0.25)
    assert rows["a3b"]["e_above_hull_mev"] == pytest.approx(250.0)
    assert "0.500 CuAu" in rows["a3b"]["decomposition"] and "Cu" in rows["a3b"]["decomposition"]
    assert set(payload["stable"]) == {"Cu", "Au", "CuAu"}
    figure = plot_figure(payload)
    assert figure is not None and figure["data"]


def test_missing_endpoint_draws_no_diagram():
    entries = [e for e in _binary_entries() if e.entry_id != "b"]
    payload = build_hull(("Cu", "Au"), entries)
    assert payload["status"] == "missing_endpoints"
    assert payload["missing_endpoints"] == ["Au"]


def test_no_entries():
    assert build_hull(("Cu", "Au"), [])["status"] == "empty"


# --- remote scan (run locally against a fake workspace) -----------------------

POSCAR_CUAU = """CuAu
1.0
4 0 0
0 4 0
0 0 4
Cu Au
1 1
Direct
0 0 0
0.5 0.5 0.5
"""
POSCAR_CUS = POSCAR_CUAU.replace("Cu Au", "Cu S")


def _job_record(tmp_path, job_id, poscar, recipe="relaxed_energy"):
    run_dir = f"{tmp_path.as_posix()}/flows/run_{job_id}"
    workflow = desired_output_workflow_spec(recipe)
    state = {
        "job_id": job_id,
        "run_dir": run_dir,
        "submission_spec": {
            "flow_spec": {
                "workflow_spec": workflow.to_dict(),
                "structure": {"type": "pasted_text", "format": "poscar", "text": poscar},
            },
            "paths": {"run_dir": run_dir},
            "potcar": {"functional": "PBE_64", "target": "secret-path-not-needed"},
            "runner": {"python": "/remote/python"},
        },
    }
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    (logs / f"job_{job_id}.json").write_text(json.dumps(state), encoding="utf-8")


class LocalRunner:
    """Runs the remote source with the local interpreter; records the calls."""

    def __init__(self):
        self.calls = []

    def connect(self, profile):
        pass

    def close(self):
        pass

    def run_python(self, source, *, python, env=None, check=False, timeout_s=None):
        self.calls.append(source)
        completed = subprocess.run(
            [sys.executable, "-c", source], capture_output=True, text=True, timeout=120
        )
        return RemoteCommandResult("python", completed.returncode, completed.stdout, completed.stderr)


def test_collector_scans_records_and_reads_only_relaxed_energy_runs(tmp_path, monkeypatch):
    _job_record(tmp_path, "101", POSCAR_CUAU)
    _job_record(tmp_path, "102", POSCAR_CUAU, recipe="phonons")
    _job_record(tmp_path, "103", POSCAR_CUS)  # S is outside Cu-Au
    monkeypatch.setattr(collector, "DEFAULT_LOGS_DIR", str(tmp_path / "logs"))
    collector.clear_cache()
    runner = LocalRunner()

    result = collector.collect_runs(("Cu", "Au"), runner_factory=lambda: runner, use_cache=False)

    records = {record.job_id: record for record in result["records"]}
    assert set(records) == {"101", "102"}
    assert records["101"].recipe == "relaxed_energy"
    assert records["102"].recipe == "phonons"
    assert records["101"].output_dir.startswith(f"{tmp_path.as_posix()}/flows/run_101/")
    # The Relaxed Energy run had no vasprun.xml: read, and reported unfinished.
    assert records["101"].outputs == {"output_dir": records["101"].output_dir, "error": "no vasprun.xml"}
    assert records["102"].outputs == {}
    assert len(runner.calls) == 2
    # Read-only: the remote source writes nothing.
    for source in runner.calls:
        assert not re.search(r"open\([^)]*['\"][wa]['\"]", source)
        assert "os.remove" not in source and "shutil" not in source


def test_collector_caches_per_chemical_system(tmp_path, monkeypatch):
    _job_record(tmp_path, "101", POSCAR_CUAU)
    monkeypatch.setattr(collector, "DEFAULT_LOGS_DIR", str(tmp_path / "logs"))
    collector.clear_cache()
    runner = LocalRunner()
    first = collector.collect_runs(("Au", "Cu"), runner_factory=lambda: runner)
    second = collector.collect_runs(("Cu", "Au"), runner_factory=lambda: runner)
    assert first is second
    assert len(runner.calls) == 2


# --- Materials Project panel ---------------------------------------------------

def test_materials_project_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("MP_API_KEY", raising=False)
    with pytest.raises(MaterialsProjectUnavailable, match="API key"):
        materials_project_entries(("Cu", "Au"))


def test_materials_project_failure_does_not_leak_details():
    def failing(elements):
        raise RuntimeError("401 for key abc123")

    with pytest.raises(MaterialsProjectUnavailable) as info:
        materials_project_entries(("Cu", "Au"), fetch=failing)
    assert "abc123" not in str(info.value)


def _mp_entries(elements):
    from pymatgen.entries.computed_entries import ComputedEntry

    return [
        ComputedEntry("Cu", -4.1, entry_id="mp-30"),
        ComputedEntry("Au", -3.2, entry_id="mp-81"),
        ComputedEntry("CuAu", -8.0, entry_id="mp-522"),
    ]


# --- page and routes ----------------------------------------------------------

def _fake_collect(records):
    def collect(elements, use_cache=True):
        return {"records": records, "scan": {"records_seen": 3, "records_total": 3, "truncated": False}}

    return collect


def _cuau_records():
    return [
        _record(11, {"Cu": 1}, -4.0),
        _record(12, {"Au": 1}, -3.0),
        _record(13, {"Cu": 1, "Au": 1}, -9.0),
        _record(14, {"Cu": 1, "Au": 1}, -8.5, kpoints="pymatgen with grid density = 64\n0\nGamma\n6 6 6\n"),
    ]


def test_page_payload_keeps_bmd_and_mp_apart():
    result = page.build_phase_diagram_page(
        "Cu-Au", collect=_fake_collect(_cuau_records()), mp_fetch=_mp_entries
    )
    bmd, mp = result["bmd"], result["mp"]
    assert bmd["status"] == "ok"
    assert {row["entry_id"] for row in bmd["rows"]} == {"bmd-11", "bmd-12", "bmd-13"}
    assert [row["job_id"] for row in bmd["excluded"]] == ["14"]
    assert bmd["excluded"][0]["reasons"] == [REASON_KPOINTS_OLD]
    assert mp["status"] == "ok"
    assert {row["entry_id"] for row in mp["rows"]} == {"mp-30", "mp-81", "mp-522"}


def test_remote_failure_is_shown_not_raised():
    def broken(elements, use_cache=True):
        raise OSError("connection timed out")

    result = page.build_phase_diagram_page("Cu-Au", include_mp=False, collect=broken)
    assert result["bmd"]["status"] == "error"
    assert "connection timed out" in result["bmd"]["message"]
    assert result["mp"] is None


@pytest.fixture
def client(monkeypatch):
    def no_remote(*args, **kwargs):
        raise AssertionError("the phase diagram never prepares, submits or monitors a job")

    for name in ("monitor_job", "prepare_remote_submission", "submit_remote_workflow",
                 "load_results_for_completed_job"):
        monkeypatch.setattr(main, name, no_remote)
    monkeypatch.setattr(collector, "collect_runs", _fake_collect(_cuau_records()))
    monkeypatch.delenv("MP_API_KEY", raising=False)
    return TestClient(main.app)


def test_front_page_offers_phase_diagram(client):
    html = client.get("/").text
    assert 'data-front-page-choice="phase_diagram"' in html
    assert 'href="/phase-diagram"' in html


def test_phase_diagram_is_not_a_structure_output(client):
    assert "phase_diagram" not in main.STRUCTURE_FRONT_PAGE_OUTPUTS
    # Not a Desired Output: nothing to prepare or submit.
    assert desired_output_workflow_spec("phase_diagram") is None
    # /calculate does not accept it; it goes back to the question.
    assert "What would you like to calculate?" in client.get("/calculate?output=phase_diagram").text


def test_form_page(client):
    html = client.get("/phase-diagram").text
    assert "data-phase-diagram-input" in html
    assert 'action="/phase-diagram"' in html
    assert "data-phase-diagram-mp-unavailable" in html
    assert not re.search(r'<form[^>]*action="/(submit|prepare-remote|build-workflow)"', html)


def test_build_shows_hull_table_stable_phases_and_excluded_runs(client):
    response = client.post("/phase-diagram", data={"chemical_system": "Cu-Au", "include_mp": "1"})
    assert response.status_code == 200
    html = response.text
    assert 'data-phase-diagram-section="bmd"' in html
    assert 'data-phase-diagram-row="bmd-13"' in html
    assert "Stable phases:" in html and "CuAu" in html
    assert 'data-phase-diagram-excluded-row="14"' in html
    assert "predates the 0.020" in html
    assert "data-phase-diagram-figure" in html
    # Materials Project requested but unavailable here: said so, not mixed in.
    assert 'data-phase-diagram-section="mp"' in html
    assert "no Materials Project API key" in html


def test_bad_chemical_system_is_explained(client):
    response = client.post("/phase-diagram", data={"chemical_system": "Li-Xx"})
    assert response.status_code == 400
    assert "data-phase-diagram-error" in response.text
    assert "is not an element symbol" in response.text


def test_static_output_reader_feeds_the_compatibility_check(tmp_path, monkeypatch):
    """remote_scan._read_one with a stand-in Vasprun (no real VASP output in the repo)."""

    import pymatgen.io.vasp as vasp_io
    from pymatgen.core import Lattice, Structure

    from phase_diagram import remote_scan

    structure = Structure(Lattice(CUBIC_4), ["Fe", "Fe", "O", "O"],
                          [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])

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

    outputs = remote_scan.read_static_outputs([str(tmp_path)])["outputs"][0]
    assert outputs["composition"] == {"Fe": 2.0, "O": 2.0}
    assert outputs["parameters"]["LDAUU"] == [5.3, 0.0]
    json.dumps(outputs, allow_nan=False)  # what the remote side prints

    record = RunRecord(job_id="7", run_dir="/r7", recipe="relaxed_energy",
                       potcar_functional="PBE_64", outputs=outputs)
    assert compatibility.u_by_element(outputs) == {"Fe": 5.3, "O": 0.0}
    assert compatibility.potcar_by_element(outputs) == {"Fe": "Fe_pv", "O": "O"}
    on_hull, _ = select_hull_runs([record])
    assert on_hull == [record]
    assert record.formula == "FeO"
