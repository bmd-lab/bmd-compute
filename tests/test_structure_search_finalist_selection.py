"""Finalist selection: every candidate within 5 meV/atom of the lowest (lab decisions of 16 and 28 Dec 2026).

Selection policy 2 (Lee Burton, 28 Dec 2026): BMD groups no candidates; each finalist
gets its own final static, and USPEX's own fingerprint tolerance is the only duplicate
removal. History: up to v1.11.0 (feb3628), policy 1 grouped the candidates within the
margin with pymatgen's StructureMatcher (ltol 0.1, stol 0.2, angle_tol 3) and these tests
pinned its groups on the pilot (the six strained-fcc copies one group, {g1_n08, g1_n04,
g2_n17, g1_n03} one, {g1_n07, g1_n05} one, the other five alone); that grouping test is
removed with the grouping.

The fixture is the 17 relaxed candidates of the Au USPEX pilot (attempt 4efaa264, two
generations, 2 atoms each), as USPEX wrote them; the first line of each POSCAR holds
USPEX's ``e_above_hull`` in eV/atom, the pilot's ranking energy relative to its lowest.

These are the pilot's own energies (INCAR policy v1: Gaussian SIGMA 0.05 on a coarse
mesh), whose ordering of the fcc copies is inverted. The tests use them to exercise the
selection rule on real search output; they are not a scientific result. With the BMD Static standard of INCAR policy v4 (tetrahedron,
spacing 0.020 1/A) the pilot's near-ideal fcc copy g1_n10 is lowest (+0.20 meV/atom from
ideal fcc), the strained fcc copies lie up to +4.9 meV/atom above it and the nearest
distinct family +12.6, so the window holds the fcc copies only (results of 13 Dec 2026,
Au investigation).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pymatgen.io.vasp import Poscar

from backend.structure_search import finalists, results

PILOT = Path(__file__).parent / "fixtures" / "structure_search" / "au_pilot_candidates"

def _pilot():
    structures, rows = {}, []
    for path in sorted(PILOT.glob("*.POSCAR")):
        text = path.read_text()
        above_hull = float(re.search(r"e_above_hull=([-0-9.eE]+)", text.splitlines()[0]).group(1))
        key = path.stem
        structures[key] = Poscar.from_str(text).structure
        rows.append({"key": key, "energy_ev_per_atom": -3.5 + above_hull})
    return rows, structures


def test_pilot_fixture_is_complete():
    rows, structures = _pilot()
    assert len(rows) == len(structures) == 17


def test_pilot_energies_give_every_candidate_within_the_margin_its_own_finalist():
    rows, _structures = _pilot()
    selection = finalists.select_finalists(rows)
    assert selection["policy_id"] == finalists.SELECTION_POLICY_ID
    assert selection["energy_margin_mev_per_atom"] == 5.0
    # With the pilot's (inverted) energies, g2_n15 (0), g2_n13 (+0.24) and g2_n18 (+3.88 meV/atom)
    # lie within 5 meV/atom and g1_n10 (+6.6) does not.
    # Policy 2: all three are finalists, each with its own static (v1.11.0, policy 1: one
    # finalist, g2_n15, with g2_n13 and g2_n18 as members of its StructureMatcher group).
    assert selection["candidates_within_margin"] == 3
    assert [finalist["key"] for finalist in selection["finalists"]] == ["g2_n15", "g2_n13", "g2_n18"]
    assert selection["finalists"][0]["relative_mev_per_atom"] == 0.0
    assert selection["finalists"][2]["relative_mev_per_atom"] == pytest.approx(3.880, abs=1e-3)
    energies = {row["key"]: row["energy_ev_per_atom"] for row in rows}
    assert [finalist["energy_ev_per_atom"] for finalist in selection["finalists"]] == [
        energies[key] for key in ("g2_n15", "g2_n13", "g2_n18")]
    assert all("members" not in finalist for finalist in selection["finalists"])
    assert selection["warnings"] == []


def test_the_margin_is_inclusive_and_candidates_without_energy_are_ignored():
    rows = [
        {"key": "a", "energy_ev_per_atom": -3.0},
        {"key": "b", "energy_ev_per_atom": -2.995},  # exactly 5 meV/atom above: a finalist
        {"key": "c", "energy_ev_per_atom": -2.9949},  # outside
        {"key": "d", "energy_ev_per_atom": None},
    ]
    selection = finalists.select_finalists(rows)
    assert [row["key"] for row in selection["finalists"]] == ["a", "b"]
    assert selection["finalists"][1]["relative_mev_per_atom"] == 5.0


def test_candidates_of_equal_energy_are_separate_finalists():
    # Policy 2: BMD compares no structures; two candidates are two finalists even when they
    # are copies of one structure (v1.11.0, policy 1: one StructureMatcher group).
    rows = [{"key": "a", "energy_ev_per_atom": -3.0}, {"key": "b", "energy_ev_per_atom": -3.0}]
    assert [row["key"] for row in finalists.select_finalists(rows)["finalists"]] == ["a", "b"]


def test_no_energies_select_nothing():
    selection = finalists.select_finalists([{"key": "a", "energy_ev_per_atom": None}])
    assert selection["finalists"] == []
    assert selection["warnings"]


def test_many_finalists_are_warned_about_and_never_truncated(monkeypatch):
    monkeypatch.setattr(finalists, "WARN_ABOVE_COUNT", 3)
    keys = ["sc", "bcc", "fcc", "hcp", "diamond"]
    rows = [{"key": key, "energy_ev_per_atom": -3.0 + 1e-4 * n} for n, key in enumerate(keys)]
    selection = finalists.select_finalists(rows)
    assert [row["key"] for row in selection["finalists"]] == keys
    [warning] = selection["warnings"]
    # v1.11.0 (policy 1): "5 distinct structures ...".
    assert "5 candidates" in warning and "all are finalists" in warning


def test_selection_from_a_search_uses_the_ranked_candidates(monkeypatch):
    rows, structures = _pilot()
    ids = {key: n for n, key in enumerate(sorted(structures), 1)}
    candidates = [
        {"results_folder": "results1", "id": ids[row["key"]], "energy_ev_per_atom": row["energy_ev_per_atom"]}
        for row in rows
    ]
    requested = []

    def fake_summary(calculation_dir):
        # Every ranked candidate is returned (v1.11.0: called with max_candidates=10**9).
        return {"candidates": candidates, "warnings": ["a summary warning"]}

    def fake_load(calculation_dir, wanted, *, results_folder):
        requested.append((results_folder, sorted(wanted)))
        by_id = {n: structures[key] for key, n in ids.items()}
        return {n: by_id[n] for n in wanted}

    monkeypatch.setattr(results, "summarise_search", fake_summary)
    monkeypatch.setattr(results, "load_structures", fake_load)
    selection = finalists.select_finalists_from_search("/search")
    assert requested == [("results1", sorted(ids[k] for k in ("g2_n15", "g2_n13", "g2_n18")))]
    assert [finalist["key"] for finalist in selection["finalists"]] == [
        ("results1", ids[k]) for k in ("g2_n15", "g2_n13", "g2_n18")]
    assert selection["warnings"] == ["a summary warning"]


def test_a_finalist_without_a_structure_is_refused(monkeypatch):
    def fake_summary(calculation_dir):
        return {"candidates": [{"results_folder": "results1", "id": 7, "energy_ev_per_atom": -1.0}], "warnings": []}

    def fake_load(calculation_dir, wanted, *, results_folder):
        raise results.USPEXResultsError("Individual(s) [7] not found")

    monkeypatch.setattr(results, "summarise_search", fake_summary)
    monkeypatch.setattr(results, "load_structures", fake_load)
    with pytest.raises(results.USPEXResultsError, match="not found"):
        finalists.select_finalists_from_search("/search")


def test_selection_record():
    record = finalists.selection_record()
    assert record["policy_id"] == "bmd_compute.structure_search_finalist_selection"
    assert record["energy_margin_mev_per_atom"] == 5.0
    assert record["truncation"] == "never"
    # Policy 2: no BMD grouping (v1.11.0, policy 1: "tolerances" {"ltol": 0.1, "stol": 0.2,
    # "angle_tol": 3.0}).
    assert record["policy_version"] == finalists.SELECTION_POLICY_VERSION == 2
    assert record["deduplication"]["method"] == "none by BMD"
    assert "toleranceFing" in record["deduplication"]["uspex"]
    assert "tolerances" not in record["deduplication"]
    assert record["lab_decision"]["date"] == "2026-12-16"
    assert record["grouping_decision"]["date"] == "2026-12-28"
    assert not hasattr(finalists, "MATCHER_TOLERANCES")
