"""Submitting a structure search from the website (PR A).

The browser route calls the machine API's in-process search functions under
``browser:structure_search``, against the same fake POWER as the machine-API
tests. D-007's limits, the acknowledged resource request and the production
switch are checked on the server.
"""

from __future__ import annotations

import json
import re
import time

import pytest
from fastapi.testclient import TestClient

import main
from compute_api import structure_search_browser as browser
from test_machine_api_execution import power, state_dir, tokens  # noqa: F401 - pytest fixtures
from test_machine_api_structure_search_attempts import search_record, write_search_record
from test_machine_api_structure_search_staging import WORKSPACE, cluster  # noqa: F401 - pytest fixtures


@pytest.fixture
def site():
    return TestClient(main.app)


def wait_for(attempt_id, timeout=60.0):
    deadline = time.monotonic() + timeout
    while browser.submission_running(attempt_id) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not browser.submission_running(attempt_id)


def reviewed(formula="Si"):
    review = browser.review(formula, {})
    return {"formula": formula, "expected_plan_digest": review["plan_digest"],
            "resources_sha256": review["resources_sha256"]}


def submit_form(site, form, *, acknowledge=True):
    data = dict(form)
    if acknowledge:
        data["acknowledge"] = "yes"
    return site.post("/structure-searches", data=data, follow_redirects=False)


def submitted_search(site, cluster):
    response = submit_form(site, reviewed())
    assert response.status_code == 303, response.text
    attempt_id = response.headers["location"].rsplit("/", 1)[1]
    wait_for(attempt_id)
    return attempt_id


# --- the confirmation step --------------------------------------------------------------------


def test_the_plan_page_offers_review_and_submit(site, state_dir):
    html = site.post("/predict", data={"formula": "Si"}).text
    assert re.search(r'<form action="/predict/review"[^>]*data-prediction-review-form', html)
    assert re.search(r"<button type=\"submit\" data-prediction-submit>Review and Submit</button>", html)
    assert "not yet available" not in html.split("data-prediction-review-form")[1][:400]


def test_review_shows_the_exact_resource_request_and_limits_without_touching_power(site, state_dir, cluster):
    response = site.post("/predict/review", data={"formula": "Si"})
    html = response.text
    assert response.status_code == 200
    review = response.context["prediction"]["review"]
    request = review["resources"]["request"]
    assert request["walltime"] == "168:00:00" and request["nodes"] == 1
    assert review["can_submit"] is True and review["problems"] == []
    assert review["limits"] == {"decision": browser.LIMITS_DECISION, "max_active": None, "max_nodes": None,
                                "max_walltime": "240:00:00", "automatic_retries": 0}
    assert "no website cap" in html
    assert "data-prediction-review-resources" in html and "leeburton-pool" in html
    assert 'name="acknowledge" value="yes"' in html
    assert f'value="{review["resources_sha256"]}"' in html
    assert cluster.sbatch_runs == 0
    assert not list(cluster.at(WORKSPACE).iterdir())
    assert browser.recent() == []


def test_review_says_when_submission_is_switched_off(site, state_dir, monkeypatch):
    monkeypatch.delenv(browser.EXECUTION_ENV)
    response = site.post("/predict/review", data={"formula": "Si"})
    review = response.context["prediction"]["review"]
    assert review["can_submit"] is False
    assert any(browser.EXECUTION_ENV in problem for problem in review["problems"])
    assert re.search(r"<button type=\"submit\" data-prediction-submit disabled>", response.text)


# --- submission -------------------------------------------------------------------------------


def test_a_confirmed_search_is_staged_promoted_and_submitted_once(site, state_dir, cluster):
    attempt_id = submitted_search(site, cluster)
    record = browser.BrowserSearchStore.from_environment().read(attempt_id)
    assert record["status"] == browser.STATUS_SUBMITTED and record["error"] is None
    assert record["job_id"] and cluster.sbatch_runs == 1
    assert record["principal"] == "browser:structure_search" and record["automatic_retries"] == 0
    ledger = search_record(state_dir, attempt_id)
    assert ledger["principal"] == "browser:structure_search" and ledger["state"] == "SUBMITTED"
    assert ledger["plan_digest"] == record["plan_digest"]
    page = site.get(f"/structure-searches/{attempt_id}")
    assert page.status_code == 200
    assert record["job_id"] in page.text and "data-structure-search-cancel" in page.text
    assert [item["attempt_id"] for item in browser.recent()] == [attempt_id]


def test_an_unacknowledged_submission_is_refused(site, state_dir, cluster):
    response = submit_form(site, reviewed(), acknowledge=False)
    assert response.status_code == 409
    assert 'data-prediction-review-error="not_acknowledged"' in response.text
    assert cluster.sbatch_runs == 0 and browser.recent() == []


def test_nothing_is_submitted_when_the_switch_is_off(site, state_dir, cluster, monkeypatch):
    form = reviewed()
    monkeypatch.delenv(browser.EXECUTION_ENV)
    response = submit_form(site, form)
    assert response.status_code == 503
    assert 'data-prediction-review-error="execution_disabled"' in response.text
    assert cluster.sbatch_runs == 0 and browser.recent() == []


def test_a_changed_resource_request_is_refused(site, state_dir, cluster):
    form = {**reviewed(), "resources_sha256": "sha256:" + "0" * 64}
    response = submit_form(site, form)
    assert response.status_code == 409
    assert 'data-prediction-review-error="resources_changed"' in response.text
    assert cluster.sbatch_runs == 0


def test_the_website_sets_no_cap_on_active_searches(site, state_dir):
    # D-034 (3): no website cap on concurrent searches; POWER and SLURM allocate.
    assert browser.MAX_ACTIVE_SEARCHES is None
    store = browser.BrowserSearchStore.from_environment()
    for index in range(8):
        store.write({"attempt_id": f"00000000-0000-4000-8000-00000000000{index}", "status": "submitting",
                     "formula": "Si", "created_at": f"2026-12-24T00:00:0{index}Z"})
    review = site.post("/predict/review", data={"formula": "Si"}).context["prediction"]["review"]
    assert review["active_searches"] == 8
    assert review["problems"] == [] and review["can_submit"] is True


def test_a_concurrency_cap_if_set_again_still_refuses_under_the_lock(site, state_dir, cluster, monkeypatch):
    monkeypatch.setattr(browser, "MAX_ACTIVE_SEARCHES", 4)
    store = browser.BrowserSearchStore.from_environment()
    for index in range(browser.MAX_ACTIVE_SEARCHES):
        store.write({"attempt_id": f"00000000-0000-4000-8000-00000000000{index}", "status": "submitting",
                     "formula": "Si", "created_at": f"2026-12-24T00:00:0{index}Z"})
    response = submit_form(site, reviewed())
    assert response.status_code == 409
    assert 'data-prediction-review-error="too_many_active"' in response.text
    assert cluster.sbatch_runs == 0
    assert len(store.records()) == browser.MAX_ACTIVE_SEARCHES


def test_finished_or_failed_searches_do_not_count_against_the_limit(state_dir):
    store = browser.BrowserSearchStore.from_environment()
    for index in range(4):
        store.write({"attempt_id": f"00000000-0000-4000-8000-00000000000{index}", "status": "submit_failed",
                     "formula": "Si", "created_at": "2026-12-24T00:00:00Z"})
    assert browser.active_searches(store) == []


@pytest.mark.parametrize("request_, broken", [
    ({"nodes": 1, "walltime": "168:00:00"}, False),
    ({"nodes": 2, "walltime": "24:00:00"}, False),
    ({"nodes": 8, "walltime": "24:00:00"}, False),  # D-034 (3): no website node cap
    ({"nodes": 1, "walltime": "240:00:00"}, False),  # D-034 (2): 10 days allowed
    ({"nodes": 1, "walltime": "240:00:01"}, True),
])
def test_node_and_walltime_limits(request_, broken):
    assert bool(browser.limit_problems(request_)) is broken


def test_a_rejected_submission_is_recorded_and_never_retried_automatically(site, state_dir, cluster):
    cluster.sbatch_mode = "reject"
    attempt_id = submitted_search(site, cluster)
    record = browser.BrowserSearchStore.from_environment().read(attempt_id)
    assert record["status"] == browser.STATUS_FAILED and record["error"]["step"] == "submission"
    assert cluster.sbatch_runs == 1
    time.sleep(0.3)
    assert cluster.sbatch_runs == 1
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert "data-structure-search-failure" in page


# --- monitoring, cancellation, results ---------------------------------------------------------


def test_cancelling_needs_the_confirmation_box(site, state_dir, cluster):
    attempt_id = submitted_search(site, cluster)
    refused = site.post(f"/structure-searches/{attempt_id}/cancel", data={}, follow_redirects=False)
    assert refused.status_code == 409 and 'data-structure-search-error="not_confirmed"' in refused.text
    assert search_record(state_dir, attempt_id)["state"] == "SUBMITTED"
    accepted = site.post(f"/structure-searches/{attempt_id}/cancel", data={"confirm": "yes"},
                         follow_redirects=False)
    assert accepted.status_code == 303, accepted.text
    assert search_record(state_dir, attempt_id)["state"] in ("CANCEL_REQUESTED", "SEARCH_CANCELLED")


def test_results_are_refused_while_the_search_runs(site, state_dir, cluster):
    # USPEX is still writing its tables. (v1.11.0, feb3628: refused until SEARCH_COMPLETED, "not_completed".)
    attempt_id = submitted_search(site, cluster)
    response = site.post(f"/structure-searches/{attempt_id}/results", follow_redirects=False)
    assert response.status_code == 409 and 'data-structure-search-error="not_ended"' in response.text


@pytest.mark.parametrize("state", ["SEARCH_CANCELLED", "SEARCH_TIMED_OUT", "SEARCH_FAILED"])
def test_a_search_that_did_not_complete_returns_its_evaluated_candidates_marked(site, state_dir, cluster, state):
    # Item 1 and Q2 (28 Dec 2026): fetched in every terminal state, marked, and finalists planned with the
    # search's state in their origin (v1.11.0, feb3628: "not_completed", nothing returned).
    from compute_api import structure_search_browser_finalists as finalists_browser

    attempt_id = submitted_search(site, cluster)
    record = search_record(state_dir, attempt_id)
    record["state"] = state
    write_search_record(state_dir, record)
    results = cluster.at(f"{WORKSPACE}/{record['staging']['run_name']}") / "search" / "results1"
    results.mkdir(parents=True, exist_ok=True)
    (results / "Individuals").write_text(INDIVIDUALS)
    (results / "Parameters.txt").write_text("% atomType\nSi\n% EndAtomType\n")
    (results / "gatheredPOSCARS").write_text(GATHERED)
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert "data-structure-search-fetch-results" in page
    response = site.post(f"/structure-searches/{attempt_id}/results", follow_redirects=False)
    assert response.status_code == 303, response.text
    document = browser.read_results(attempt_id)
    assert document["search_state"] == state
    assert [c["id"] for c in document["summary"]["candidates"]] == [2, 1]
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert f'data-structure-search-results-state="{state}"' in page
    assert "these are the candidates USPEX evaluated before it ended" in page
    fin = finalists_browser.read(attempt_id)
    assert fin["members"] and all(m["origin"]["search_state"] == state for m in fin["members"])


INDIVIDUALS = (
    "generation   number   num_atoms_all    energy   cell_volume   space_group            "
    "origin   parents   e_above_hull   opt_property   quasi_entropy   a_order   s_order\n"
    "         1        1             [2]    -10.800        40.000             1    Random        []"
    "          0.000          0.000           0.000     1.000     1.000\n"
    "         1        2             [2]    -10.900        40.000           227    Random        []"
    "          0.000          0.000           0.000     1.000     1.000\n"
)


GATHERED = "".join(
    f"number={number}, energy={energy}, e_above_hull=0.0, opt_property=0.0\n1.0\n{lattice}\nSi\n2\nDirect\n"
    "0.0 0.0 0.0\n0.25 0.25 0.25\n"
    for number, energy, lattice in (
        (1, -10.8, "3.0 0.0 0.0\n0.0 3.0 0.0\n0.0 0.0 4.4444444444"),
        (2, -10.9, "0.0 2.715 2.715\n2.715 0.0 2.715\n2.715 2.715 0.0"),
    )
)


def test_a_completed_search_shows_its_ranked_candidates(site, state_dir, cluster):
    attempt_id = submitted_search(site, cluster)
    record = search_record(state_dir, attempt_id)
    record["state"] = "SEARCH_COMPLETED"
    write_search_record(state_dir, record)
    results = cluster.at(f"{WORKSPACE}/{record['staging']['run_name']}") / "search" / "results1"
    results.mkdir(parents=True, exist_ok=True)
    (results / "Individuals").write_text(INDIVIDUALS)
    (results / "Parameters.txt").write_text("% atomType\nSi\n% EndAtomType\n")
    (results / "gatheredPOSCARS").write_text(GATHERED)
    response = site.post(f"/structure-searches/{attempt_id}/results", follow_redirects=False)
    assert response.status_code == 303, response.text
    summary = browser.read_results(attempt_id)["summary"]
    assert [c["id"] for c in summary["candidates"]] == [2, 1]
    assert summary["candidates"][0]["formula"] == "Si2"
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert "data-structure-search-results" in page and "Ranked Candidates" in page
    assert json.loads((browser.BrowserSearchStore.from_environment().results_dir / attempt_id
                       / "summary.json").read_text())["files"] == ["results1/Individuals", "results1/Parameters.txt",
                                                                     "results1/gatheredPOSCARS"]


def test_every_results_folder_and_every_file_size_is_fetched(site, state_dir, cluster):
    # Audit items 19 and 20 (28 Dec 2026): every results<N>/ folder and no per-file cap
    # (v1.11.0, feb3628: at most 10 folders, and a file over 16 MiB refused the whole fetch).
    attempt_id = submitted_search(site, cluster)
    record = search_record(state_dir, attempt_id)
    record["state"] = "SEARCH_COMPLETED"
    write_search_record(state_dir, record)
    search = cluster.at(f"{WORKSPACE}/{record['staging']['run_name']}") / "search"
    for index in range(1, 12):
        folder = search / f"results{index}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "Individuals").write_text(INDIVIDUALS)
        (folder / "Parameters.txt").write_text("% atomType\nSi\n% EndAtomType\n")
        (folder / "gatheredPOSCARS").write_text(GATHERED)
    large = "% atomType\nSi\n% EndAtomType\n" + "\n" * (17 * 1024 * 1024)
    (search / "results11" / "Parameters.txt").write_text(large)
    response = site.post(f"/structure-searches/{attempt_id}/results", follow_redirects=False)
    assert response.status_code == 303, response.text
    document = browser.read_results(attempt_id)
    assert "results11/Parameters.txt" in document["files"] and document["unreadable"] == []
    assert document["summary"]["results_folders"] == [f"results{index}" for index in range(1, 12)]
    local = browser.BrowserSearchStore.from_environment().results_dir / attempt_id / "search"
    assert (local / "results11" / "Parameters.txt").stat().st_size == len(large)


def test_a_file_that_cannot_be_read_safely_is_listed_and_the_rest_returned(site, state_dir, cluster):
    # Audit item 20: one unreadable file no longer refuses the fetch (v1.11.0: results_unreadable, 503).
    attempt_id = submitted_search(site, cluster)
    record = search_record(state_dir, attempt_id)
    record["state"] = "SEARCH_COMPLETED"
    write_search_record(state_dir, record)
    results = cluster.at(f"{WORKSPACE}/{record['staging']['run_name']}") / "search" / "results1"
    results.mkdir(parents=True, exist_ok=True)
    (results / "Individuals").write_text(INDIVIDUALS)
    (results / "Parameters.txt").write_text("% atomType\nSi\n% EndAtomType\n")
    (results / "gatheredPOSCARS").write_text(GATHERED)
    (results / "BESTIndividuals").mkdir()  # not a regular file
    response = site.post(f"/structure-searches/{attempt_id}/results", follow_redirects=False)
    assert response.status_code == 303, response.text
    document = browser.read_results(attempt_id)
    assert document["unreadable"] == [{"file": "results1/BESTIndividuals", "reason": "not_regular"}]
    assert [c["id"] for c in document["summary"]["candidates"]] == [2, 1]
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert "Not fetched (could not be read safely): results1/BESTIndividuals (not_regular)" in page


def test_every_ranked_candidate_is_on_the_page_50_to_a_page(site, state_dir, cluster):
    # Audit item 18: all candidates, paginated (v1.11.0, feb3628: the first 20 only).
    attempt_id = submitted_search(site, cluster)
    record = search_record(state_dir, attempt_id)
    record["state"] = "SEARCH_COMPLETED"
    write_search_record(state_dir, record)
    rows = "".join(
        f"         1      {n:3d}             [2]    {-10.0 - n / 1000:.3f}        40.000             1    Random        []"
        "          0.000          0.000           0.000     1.000     1.000\n" for n in range(1, 61))
    gathered = "".join(
        f"number={n}, energy=-10.0, e_above_hull=0.0, opt_property=0.0\n1.0\n3.0 0.0 0.0\n0.0 3.0 0.0\n0.0 0.0 4.4\n"
        "Si\n2\nDirect\n0.0 0.0 0.0\n0.25 0.25 0.25\n" for n in range(1, 61))
    results = cluster.at(f"{WORKSPACE}/{record['staging']['run_name']}") / "search" / "results1"
    results.mkdir(parents=True, exist_ok=True)
    (results / "Individuals").write_text(INDIVIDUALS.splitlines(keepends=True)[0] + rows)
    (results / "Parameters.txt").write_text("% atomType\nSi\n% EndAtomType\n")
    (results / "gatheredPOSCARS").write_text(gathered)
    assert site.post(f"/structure-searches/{attempt_id}/results", follow_redirects=False).status_code == 303
    assert len(browser.read_results(attempt_id)["summary"]["candidates"]) == 60
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert page.count('data-candidate-page="1"') == 50 and page.count('data-candidate-page="2"') == 10
    assert len(re.findall(r'<tr data-candidate-page="2" hidden>', page)) == 10
    assert 'data-candidate-page-button="2"' in page


def test_a_state_derived_with_an_unverified_identity_says_so_on_the_page(site, state_dir, cluster):
    # Audit item 29 (28 Dec 2026): the state is shown with the reason (v1.11.0, feb3628: never derived).
    attempt_id = submitted_search(site, cluster)
    record = search_record(state_dir, attempt_id)
    record["state"] = "SEARCH_COMPLETED"
    record["monitoring"] = {**(record.get("monitoring") or {}), "terminal": {
        "state": "SEARCH_COMPLETED", "identity": "unverified",
        "identity_unverified_reason": "clock skew 400 s is too large to compare times"}}
    write_search_record(state_dir, record)
    page = site.get(f"/structure-searches/{attempt_id}").text
    assert "data-structure-search-identity-unverified" in page
    assert "Identity not verified: clock skew 400 s is too large to compare times." in page


def test_the_search_limits_are_read_from_one_place():
    # BMD Lab policy D-034 (v0.3.5): a policy change edits SEARCH_LIMITS and this pin, nothing else.
    assert browser.SEARCH_LIMITS == {"decision": "D-034 (BMD Lab policy v0.3.5, in force from 24 Dec 2026)",
                                     "max_active": None, "max_nodes": None, "max_walltime": "240:00:00",
                                     "automatic_retries": 0}
    assert browser.MAX_WALLTIME_SECONDS == 240 * 3600


def test_the_walltime_field_sets_the_search_request_up_to_the_cap(site, state_dir):
    html = site.get("/predict").text
    assert re.search(r'<input name="search_walltime"[^>]*data-search-walltime', html)
    assert "Search walltime (H:MM:SS, at most 240:00:00)" in html
    data = {"formula": "MgO", "min_atoms": "2", "max_atoms": "8", "num_generations": "10"}
    review = site.post("/predict/review", data={**data, "search_walltime": "24:00:00"}).context["prediction"]["review"]
    assert review["resources"]["request"]["walltime"] == "24:00:00" and review["problems"] == []
    review = site.post("/predict/review", data={**data, "search_walltime": "240:00:00"}).context["prediction"]["review"]
    assert review["resources"]["request"]["walltime"] == "240:00:00" and review["problems"] == []
    review = site.post("/predict/review", data={**data, "search_walltime": "240:00:01"}).context["prediction"]["review"]
    assert review["can_submit"] is False
    assert any("at most 240:00:00" in problem for problem in review["problems"])
