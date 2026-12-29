"""Finalist refinement of a website structure search (PR B).

Selecting and planning the finalists is local and submits nothing; the
finalist statics are submitted only after the user confirms them and their
cost, and their final energies are read back on refresh. Planning, POWER and
the remote reads are replaced by fakes where a test does not need them.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pymatgen.core import Lattice, Structure

import main
from compute_api import structure_search_browser as browser
from compute_api import structure_search_browser_finalists as finalists_browser
from test_machine_api_execution import power, state_dir, tokens  # noqa: F401 - pytest fixtures
from test_machine_api_structure_search_attempts import search_record, write_search_record
from test_machine_api_structure_search_staging import WORKSPACE, cluster  # noqa: F401 - pytest fixtures
from test_structure_search_browser import submitted_search

PLAN_DIGEST = "a" * 64

DIAMOND = Structure(Lattice([[0, 2.715, 2.715], [2.715, 0, 2.715], [2.715, 2.715, 0]]),
                    ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])
HEXAGONAL = Structure(Lattice.hexagonal(2.6, 4.8), ["Si", "Si"], [[0, 0, 0], [1 / 3, 2 / 3, 0.5]])
SIMPLE = Structure(Lattice.tetragonal(2.5, 5.2), ["Si", "Si"], [[0, 0, 0], [0.5, 0.5, 0.5]])

# Individual 2 (diamond) is lowest; 1 is 2.5 meV/atom above it (a finalist); 3 is 200 meV/atom above.
INDIVIDUALS = (
    "generation   number   num_atoms_all    energy   cell_volume   space_group            "
    "origin   parents   e_above_hull   opt_property   quasi_entropy   a_order   s_order\n"
    "         1        1             [2]    -10.895        28.000           194    Random        []"
    "          0.000          0.000           0.000     1.000     1.000\n"
    "         1        2             [2]    -10.900        40.000           227    Random        []"
    "          0.000          0.000           0.000     1.000     1.000\n"
    "         1        3             [2]    -10.500        32.000           139    Random        []"
    "          0.000          0.000           0.000     1.000     1.000\n"
)


def _poscar_block(number: int, energy: float, structure: Structure) -> str:
    lattice = "\n".join("  ".join(f"{x:20.10f}" for x in row) for row in structure.lattice.matrix)
    coords = "\n".join("  ".join(f"{x:20.10f}" for x in site.frac_coords) for site in structure)
    return (f"number={number}, energy={energy}, e_above_hull=0.0, opt_property=0.0\n1.0\n{lattice}\n"
            f"Si\n{len(structure)}\nDirect\n{coords}\n")


GATHERED = (_poscar_block(1, -10.895, HEXAGONAL) + _poscar_block(2, -10.900, DIAMOND)
            + _poscar_block(3, -10.500, SIMPLE))


def write_results(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "Individuals").write_text(INDIVIDUALS)
    (folder / "Parameters.txt").write_text("% atomType\nSi\n% EndAtomType\n")
    (folder / "gatheredPOSCARS").write_text(GATHERED)


def fetched_search(state_dir):
    """A completed website search whose results are already in the local store (no POWER)."""

    from backend.structure_search.results import summarise_search

    store = browser.BrowserSearchStore.from_environment()
    attempt_id = str(uuid.uuid4())
    store.write({"attempt_id": attempt_id, "formula": "Si", "plan_digest": PLAN_DIGEST, "status": "submitted"})
    local = store.results_dir / attempt_id / "search"
    write_results(local / "results1")
    summary = summarise_search(str(local))
    (store.results_dir / attempt_id / "summary.json").write_text(
        json.dumps({"summary": summary, "files": []}))
    return attempt_id


def fake_planner(structure):
    text = structure.to(fmt="poscar")
    member = SimpleNamespace(structure_text=text, structure_sha256="b" * 64, plan_digest="c" * 64,
                             modifiers=["spin_polarized"], removed_dispersion_triggers=[], core_hours=12.5,
                             cpus=48, walltime="04:00:00")
    return member, None


def selected(state_dir, **kwargs):
    attempt_id = fetched_search(state_dir)
    kwargs.setdefault("member_planner", fake_planner)
    kwargs.setdefault("soc_kept", lambda text, modifiers: True)
    return attempt_id, finalists_browser.select(attempt_id, **kwargs)


# --- selection and planning (local) -----------------------------------------------------------


def test_finalists_within_the_margin_are_selected_and_planned_without_submitting(state_dir):
    attempt_id, record = selected(state_dir)
    assert record["status"] == finalists_browser.STATUS_REVIEW
    assert record["desired_output"] == "phase_diagram_static"
    keys = [member["key"] for member in record["members"]]
    assert sorted(keys) == ["results1-1", "results1-2"]
    by_key = {member["key"]: member for member in record["members"]}
    assert by_key["results1-2"]["relative_search_mev_per_atom"] == pytest.approx(0.0)
    assert by_key["results1-1"]["relative_search_mev_per_atom"] == pytest.approx(2.5, abs=0.01)
    assert record["total_core_hours"] == 25.0
    for member in record["members"]:
        assert member["state"] == finalists_browser.MEMBER_TO_CALCULATE and member["job_id"] is None
        assert member["attempt_id"] == finalists_browser.finalist_attempt_id(attempt_id, member["key"])
        assert member["origin"]["search_plan_digest"] == PLAN_DIGEST
        assert member["origin"]["search_energy_grade"].startswith("search-grade")
        # Selection policy 2 (28 Dec 2026): no groups, so no group size (v1.11.0 recorded one).
        assert "group_size" not in member
    assert record["selection"]["policy_version"] == 2
    assert finalists_browser.read(attempt_id) == record


def test_finalist_attempt_ids_are_deterministic_and_distinct():
    first = finalists_browser.finalist_attempt_id("s", "results1-1")
    assert first == finalists_browser.finalist_attempt_id("s", "results1-1")
    assert first != finalists_browser.finalist_attempt_id("s", "results1-2")
    assert first != finalists_browser.finalist_attempt_id("t", "results1-1")


def test_selection_needs_fetched_results(state_dir):
    store = browser.BrowserSearchStore.from_environment()
    attempt_id = str(uuid.uuid4())
    store.write({"attempt_id": attempt_id, "formula": "Si", "plan_digest": PLAN_DIGEST, "status": "submitted"})
    with pytest.raises(browser.BrowserSearchError) as caught:
        finalists_browser.select(attempt_id, member_planner=fake_planner, soc_kept=lambda *a: True)
    assert caught.value.code == "no_results"


def test_a_plan_that_would_drop_soc_stops_the_selection(state_dir):
    attempt_id = fetched_search(state_dir)
    with pytest.raises(browser.BrowserSearchError) as caught:
        finalists_browser.select(attempt_id, member_planner=fake_planner, soc_kept=lambda text, modifiers: False)
    assert caught.value.code == "soc_dropped"
    assert finalists_browser.read(attempt_id) is None


def test_real_planning_uses_the_phase_diagram_static_without_d3(state_dir):
    attempt_id = fetched_search(state_dir)
    record = finalists_browser.select(attempt_id)
    for member in record["members"]:
        assert "dispersion" not in member["plan"]["modifiers"]
        assert member["plan"]["core_hours"] and member["plan"]["cpus"]
        assert member["plan"]["plan_digest"].startswith("sha256:")


def test_soc_is_kept_for_a_heavy_element_and_d3_is_stripped_for_a_layered_one():
    au = Structure(Lattice.cubic(4.08), ["Au"] * 4, [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    from phase_diagram.planning import plan_member

    planned, _plan = plan_member(au)
    assert "soc" in planned.modifiers
    assert finalists_browser._soc_kept(planned.structure_text, list(planned.modifiers))
    assert not finalists_browser._soc_kept(planned.structure_text, [m for m in planned.modifiers if m != "soc"])


# --- confirmation and submission --------------------------------------------------------------


def test_confirming_needs_the_box_and_the_switch(state_dir, monkeypatch):
    attempt_id, _record = selected(state_dir)
    with pytest.raises(browser.BrowserSearchError) as caught:
        finalists_browser.confirm(attempt_id, acknowledged=False)
    assert caught.value.code == "not_acknowledged"
    monkeypatch.delenv(browser.EXECUTION_ENV)
    with pytest.raises(browser.BrowserSearchError) as caught:
        finalists_browser.confirm(attempt_id, acknowledged=True)
    assert caught.value.code == "execution_disabled"
    assert finalists_browser.read(attempt_id)["status"] == finalists_browser.STATUS_REVIEW


def test_confirmed_finalists_are_submitted_once_each_as_phase_diagram_statics(state_dir):
    attempt_id, _record = selected(state_dir)
    calls = []

    def execute(finalist_id, request):
        calls.append((finalist_id, request))
        return {"submission": {"job_id": str(1000 + len(calls))}}

    finalists_browser.confirm(attempt_id, acknowledged=True)
    record = finalists_browser.submit_members(attempt_id, execute=execute)
    assert record["status"] == finalists_browser.STATUS_RUNNING
    assert sorted(member["job_id"] for member in record["members"]) == ["1001", "1002"]
    assert {finalist_id for finalist_id, _ in calls} == {member["attempt_id"] for member in record["members"]}
    for _finalist_id, request in calls:
        assert request.plan.desired_output == "phase_diagram_static"
        assert request.submit is True and request.labels["campaign"] == finalists_browser.CAMPAIGN_LABEL
    # Confirmed once: a second confirmation or submission is refused and nothing is executed again.
    with pytest.raises(browser.BrowserSearchError):
        finalists_browser.confirm(attempt_id, acknowledged=True)
    with pytest.raises(browser.BrowserSearchError):
        finalists_browser.submit_members(attempt_id, execute=execute)
    assert len(calls) == 2


def test_a_failed_finalist_submission_is_recorded_and_not_retried(state_dir):
    attempt_id, _record = selected(state_dir)

    def execute(finalist_id, request):
        raise browser.BrowserSearchError("rejected", "POWER refused the job.")

    finalists_browser.confirm(attempt_id, acknowledged=True)
    record = finalists_browser.submit_members(attempt_id, execute=execute)
    assert {member["state"] for member in record["members"]} == {finalists_browser.MEMBER_SUBMIT_FAILED}
    assert all("(rejected)" in member["message"] for member in record["members"])
    assert record["status"] == finalists_browser.STATUS_RUNNING


# --- final energies ---------------------------------------------------------------------------


def running(state_dir):
    attempt_id, _record = selected(state_dir)
    finalists_browser.confirm(attempt_id, acknowledged=True)
    finalists_browser.submit_members(attempt_id, execute=lambda finalist_id, request: {"submission": {"job_id": "7"}})
    return attempt_id


def test_refresh_reads_final_energies_ranks_them_and_completes(state_dir):
    attempt_id = running(state_dir)
    record = finalists_browser.read(attempt_id)
    dirs = {member["attempt_id"]: f"/power/out/{member['key']}" for member in record["members"]}
    energies = {"/power/out/results1-1": -11.0, "/power/out/results1-2": -10.98}
    checked = []

    def lookup(finalist_id):
        return {"scheduler": {"terminal": True, "state": "COMPLETED", "summary": "done"},
                "submission": {"job_id": "7"}}

    def read_outputs(output_dirs):
        return {d: {"final_energy_ev": energies[d], "natoms": 2, "electronic_converged": True,
                    "parameters": {"LSORBIT": True}} for d in output_dirs}

    def moment_check(output_dir, natoms):
        checked.append((output_dir, natoms))
        return {"status": "collapsed"}

    record = finalists_browser.refresh(attempt_id, lookup=lookup, output_dir_for=lambda m: dirs[m["attempt_id"]],
                                       read_outputs=read_outputs, moment_check=moment_check)
    assert record["status"] == finalists_browser.STATUS_COMPLETE
    outputs = {member["key"]: member["outputs"] for member in record["members"]}
    assert outputs["results1-1"]["energy_ev_per_atom"] == -5.5
    assert outputs["results1-1"]["relative_mev_per_atom"] == 0.0
    assert outputs["results1-2"]["relative_mev_per_atom"] == pytest.approx(10.0)
    assert all(o["dispersion_absent"] and o["soc"] and o["soc_moment_check"]["status"] == "collapsed"
               for o in outputs.values())
    assert sorted(checked) == [("/power/out/results1-1", 2), ("/power/out/results1-2", 2)]
    view = finalists_browser.view(attempt_id)
    assert [member["key"] for member in view["ranked"]] == ["results1-1", "results1-2"]


def test_refresh_keeps_waiting_while_a_static_runs(state_dir):
    attempt_id = running(state_dir)

    def lookup(finalist_id):
        return {"scheduler": {"terminal": False, "state": "RUNNING", "summary": "running"}}

    def never(*args, **kwargs):
        raise AssertionError("nothing is read before the static finishes")

    record = finalists_browser.refresh(attempt_id, lookup=lookup, output_dir_for=never, read_outputs=never,
                                       moment_check=never)
    assert record["status"] == finalists_browser.STATUS_RUNNING
    assert all(member["scheduler"]["state"] == "RUNNING" for member in record["members"])


def test_a_static_with_dispersion_is_flagged(state_dir):
    attempt_id = running(state_dir)

    record = finalists_browser.refresh(
        attempt_id,
        lookup=lambda finalist_id: {"scheduler": {"terminal": True}},
        output_dir_for=lambda member: f"/out/{member['key']}",
        read_outputs=lambda dirs: {d: {"final_energy_ev": -10.0, "natoms": 2, "parameters": {"IVDW": 12}}
                                   for d in dirs},
        moment_check=lambda *a: pytest.fail("no SOC, no moment check"),
    )
    assert all(member["outputs"]["dispersion_absent"] is False for member in record["members"])


# --- the website ------------------------------------------------------------------------------


@pytest.fixture
def site():
    return TestClient(main.app)


def test_the_search_page_lists_the_finalists_and_submits_them_on_confirmation(site, state_dir, cluster,
                                                                              monkeypatch):
    attempt_id = submitted_search(site, cluster)
    record = search_record(state_dir, attempt_id)
    record["state"] = "SEARCH_COMPLETED"
    write_search_record(state_dir, record)
    write_results(cluster.at(f"{WORKSPACE}/{record['staging']['run_name']}") / "search" / "results1")
    response = site.post(f"/structure-searches/{attempt_id}/results", follow_redirects=False)
    assert response.status_code == 303, response.text
    fin = finalists_browser.read(attempt_id)
    assert fin["status"] == finalists_browser.STATUS_REVIEW and len(fin["members"]) == 2
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert 'data-structure-search-finalists="review"' in page
    assert "results1-1" in page and "results1-2" in page and "no dispersion correction" in page
    assert re.search(rf'action="/structure-searches/{attempt_id}/finalists/confirm"', page)
    # Without the box nothing is submitted.
    response = site.post(f"/structure-searches/{attempt_id}/finalists/confirm", follow_redirects=False)
    assert response.status_code == 409 and 'data-structure-search-error="not_acknowledged"' in response.text
    calls = []
    monkeypatch.setattr(finalists_browser, "_default_execute",
                        lambda: lambda finalist_id, request: calls.append(finalist_id) or {"submission": {"job_id": "9"}})
    response = site.post(f"/structure-searches/{attempt_id}/finalists/confirm", data={"acknowledge": "yes"},
                         follow_redirects=False)
    assert response.status_code == 303, response.text
    deadline = time.monotonic() + 60
    while finalists_browser.submission_running(attempt_id) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert finalists_browser.read(attempt_id)["status"] == finalists_browser.STATUS_RUNNING
    assert sorted(calls) == sorted(member["attempt_id"] for member in fin["members"])
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert 'data-structure-search-finalists="running"' in page
    assert f'action="/structure-searches/{attempt_id}/finalists/refresh"' in page


def test_the_page_shows_the_planned_cost_then_the_final_energies(site, state_dir):
    attempt_id, _record = selected(state_dir)
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert 'data-structure-search-finalists="review"' in page
    assert "about 25.0 core-hours in total" in page and "no dispersion correction" in page
    attempt_id = running(state_dir)
    finalists_browser.refresh(
        attempt_id,
        lookup=lambda finalist_id: {"scheduler": {"terminal": True, "state": "COMPLETED"}},
        output_dir_for=lambda member: f"/out/{member['key']}",
        read_outputs=lambda dirs: {d: {"final_energy_ev": -11.0 if d.endswith("-1") else -10.9, "natoms": 2,
                                       "parameters": {"LSORBIT": True}} for d in dirs},
        moment_check=lambda *a: {"status": "reported", "final_total_moment_abs_mub_per_atom": 0.0012,
                                 "max_site_moment_mub": 0.003},
    )
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert 'data-structure-search-finalists="complete"' in page
    row = re.search(r'<tr data-finalist="results1-2">(.*?)</tr>', page, re.S).group(1)
    # SOC moment check 2 (item 3, Lee Burton, 28 Dec 2026): the plain final moments. History:
    # up to v1.11.0 (feb3628) the check returned {"status": "collapsed"} and the row said
    # "no D3; SOC moments collapsed".
    assert "-5.45" in row and "50.0" in row
    assert "no D3; SOC final moments: |M| 0.0012 &mu;B/atom, largest site 0.0030 &mu;B" in row
    assert "data-finalists-result" in page and "results1-1" in page.split("data-finalists-result")[1][:400]


def test_a_finalist_record_of_soc_moment_check_1_shows_its_moments_without_the_label(site, state_dir):
    # Records written up to v1.11.0 (feb3628) carry the check-1 label ("collapsed",
    # "moment_remains_review") and its tolerances; the page shows only the plain values.
    attempt_id = running(state_dir)
    finalists_browser.refresh(
        attempt_id,
        lookup=lambda finalist_id: {"scheduler": {"terminal": True, "state": "COMPLETED"}},
        output_dir_for=lambda member: f"/out/{member['key']}",
        read_outputs=lambda dirs: {d: {"final_energy_ev": -11.0, "natoms": 2, "parameters": {"LSORBIT": True}}
                                   for d in dirs},
        moment_check=lambda *a: {"version": 1, "status": "collapsed", "final_total_moment_abs_mub_per_atom": 0.0,
                                 "max_site_moment_mub": 0.0,
                                 "tolerances": {"total_mub_per_atom": 0.05, "site_mub": 0.1}},
    )
    page = site.get(f"/structure-searches/{attempt_id}").text
    row = re.search(r'<tr data-finalist="results1-2">(.*?)</tr>', page, re.S).group(1)
    assert "SOC final moments: |M| 0.0000 &mu;B/atom, largest site 0.0000 &mu;B" in row
    assert "collapsed" not in row


def test_a_finalist_record_of_selection_policy_1_still_shows_its_group_size(site, state_dir):
    # Records written up to v1.11.0 (feb3628) carry each finalist's StructureMatcher group size.
    attempt_id = running(state_dir)

    def old_record(record):
        for member in record["members"]:
            member["group_size"] = 3 if member["key"] == "results1-2" else 1

    finalists_browser._update(browser.BrowserSearchStore.from_environment(), attempt_id, old_record)
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert "results1-2 (+2 equivalent)" in page
    assert "results1-1 (+" not in page
    current = running(state_dir)
    assert "equivalent)" not in site.get(f"/structure-searches/{current}").text


# --- searches from an earlier BMD Compute (upgrade while a search runs) ------------------------


def test_the_finalists_record_which_code_planned_them(state_dir, monkeypatch):
    from compute_api.execution import current_runtime_digest

    monkeypatch.setattr(finalists_browser, "_search_runtime_digest", lambda attempt_id, store: current_runtime_digest())
    _attempt_id, record = selected(state_dir)
    planned = record["planned_with"]
    assert planned["runtime_package_sha256"] == current_runtime_digest()
    assert planned["same_package_as_search"] is True and planned["note"] is None
    assert planned["search_plan_digest"] == PLAN_DIGEST
    assert "commit" in planned and "dirty" in planned


def test_finalists_of_a_search_from_an_earlier_package_say_so(site, state_dir, monkeypatch):
    monkeypatch.setattr(finalists_browser, "_search_runtime_digest", lambda attempt_id, store: "0" * 64)
    attempt_id, record = selected(state_dir)
    planned = record["planned_with"]
    assert planned["search_runtime_package_sha256"] == "0" * 64
    assert planned["same_package_as_search"] is False
    assert "earlier BMD Compute runtime package" in planned["note"]
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert "data-finalists-planned-with" in page and "earlier BMD Compute runtime package" in page


def test_an_unrecorded_search_package_is_noted(state_dir):
    _attempt_id, record = selected(state_dir)  # the hand-made search has no ledger record
    assert record["planned_with"]["search_runtime_package_sha256"] is None
    assert "not recorded" in record["planned_with"]["note"]


def test_results_fetched_before_the_finalist_step_ask_for_a_fetch_again(site, state_dir, cluster):
    # As on v1.6.0: results were fetched (summary only, no gatheredPOSCARS) and no finalists exist.
    from backend.structure_search.results import summarise_search

    attempt_id = submitted_search(site, cluster)
    record = search_record(state_dir, attempt_id)
    record["state"] = "SEARCH_COMPLETED"
    write_search_record(state_dir, record)
    store = browser.BrowserSearchStore.from_environment()
    local = store.results_dir / attempt_id / "search" / "results1"
    local.mkdir(parents=True)
    (local / "Individuals").write_text(INDIVIDUALS)
    (local / "Parameters.txt").write_text("% atomType\nSi\n% EndAtomType\n")
    (store.results_dir / attempt_id / "summary.json").write_text(
        json.dumps({"summary": summarise_search(str(local.parent)), "files": []}))
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert "data-structure-search-finalists-missing" in page
    assert "Fetch Results Again to select this search&#39;s finalists" in page or \
        "Fetch Results Again to select this search's finalists" in page
    # Fetching again (now with gatheredPOSCARS) selects them; the hint goes, and the same package is recorded.
    write_results(cluster.at(f"{WORKSPACE}/{record['staging']['run_name']}") / "search" / "results1")
    response = site.post(f"/structure-searches/{attempt_id}/results", follow_redirects=False)
    assert response.status_code == 303, response.text
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert "data-structure-search-finalists-missing" not in page
    assert 'data-structure-search-finalists="review"' in page
    assert finalists_browser.read(attempt_id)["planned_with"]["same_package_as_search"] is True


def test_moment_files_are_read_whole(monkeypatch):
    """R20 (28 Dec 2026): OSZICAR and OUTCAR read whole; up to v1.11.0 (feb3628) at most 64 MiB."""

    import gzip

    from backend.secure_remote_read import ContainedReadError

    big = b"x" * (64 * 1024 * 1024 + 1)
    asked = []

    class Runner:
        def read_contained_file(self, root, parts, *, max_bytes):
            asked.append((parts[0], max_bytes))
            if parts[0] == "OSZICAR":
                return big
            if parts[0] == "OUTCAR.gz":
                return gzip.compress(b"outcar")
            raise ContainedReadError("missing")

    assert finalists_browser._read_text(Runner(), "/run", "OSZICAR") == big.decode()
    assert finalists_browser._read_text(Runner(), "/run", "OUTCAR") == "outcar"
    assert finalists_browser._read_text(Runner(), "/run", "INCAR") is None
    assert {max_bytes for _, max_bytes in asked} == {None}


def test_a_moment_file_that_could_not_be_read_is_not_taken_as_missing(monkeypatch):
    import contextlib

    import backend.remote_runtime as remote_runtime
    from backend.secure_remote_read import ContainedReadError

    class Runner:
        def read_contained_file(self, root, parts, *, max_bytes):
            raise ContainedReadError("silence_timeout")

    @contextlib.contextmanager
    def connected(**kwargs):
        yield Runner()

    monkeypatch.setattr(remote_runtime, "connected_remote_runner", connected)
    monkeypatch.setattr(remote_runtime, "default_connection_profile", lambda: None)
    check = finalists_browser._default_moment_check("/run", 2)
    assert check == {"status": "not_reported",
                     "reason": "the static's outputs could not be read on POWER (silence_timeout); refresh again"}
