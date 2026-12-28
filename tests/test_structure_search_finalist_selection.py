"""Finalist selection: every distinct structure within 5 meV/atom of the lowest (lab decision, 16 Dec 2026).

The fixture is the 17 relaxed candidates of the Au USPEX pilot (attempt 4efaa264, two
generations, 2 atoms each), as USPEX wrote them; the first line of each POSCAR holds
USPEX's ``e_above_hull`` in eV/atom, the pilot's ranking energy relative to its lowest.

These are the pilot's own energies (INCAR policy v1: Gaussian SIGMA 0.05 on a coarse
mesh), whose ordering of the fcc copies is inverted. The tests use them to exercise the
selection rule and the structure matcher on real search output; they are not a
scientific result. With the BMD Static standard of INCAR policy v4 (tetrahedron,
spacing 0.020 1/A) the pilot's near-ideal fcc copy g1_n10 is lowest (+0.20 meV/atom from
ideal fcc), the strained fcc copies lie up to +4.9 meV/atom above it and the nearest
distinct family +12.6, so the window again holds one group, the fcc copies, with g1_n10
as its representative (results of 13 Dec 2026, Au investigation).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp import Poscar

from backend.structure_search import finalists, results

PILOT = Path(__file__).parent / "fixtures" / "structure_search" / "au_pilot_candidates"

# Groups the matcher tolerances give on the pilot's 17 candidates (lowest member first).
PILOT_GROUPS = [
    ["g2_n15", "g2_n13", "g2_n18", "g1_n10", "g2_n14", "g2_n20"],
    ["g1_n08", "g1_n04", "g2_n17", "g1_n03"],
    ["g1_n06"],
    ["g2_n11"],
    ["g1_n09"],
    ["g1_n02"],
    ["g1_n07", "g1_n05"],
    ["g2_n12"],
]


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
    assert sorted(key for group in PILOT_GROUPS for key in group) == sorted(structures)


def test_pilot_energies_give_one_finalist_within_the_margin():
    rows, structures = _pilot()
    selection = finalists.select_finalists(rows, structures)
    assert selection["policy_id"] == finalists.SELECTION_POLICY_ID
    assert selection["energy_margin_mev_per_atom"] == 5.0
    # With the pilot's (inverted) energies, g2_n15 (0), g2_n13 (+0.24) and g2_n18 (+3.88 meV/atom)
    # lie within 5 meV/atom and g1_n10 (+6.6) does not.
    assert selection["candidates_within_margin"] == 3
    [finalist] = selection["finalists"]
    assert finalist["key"] == "g2_n15"
    assert finalist["relative_mev_per_atom"] == 0.0
    assert [member["key"] for member in finalist["members"]] == ["g2_n15", "g2_n13", "g2_n18"]
    assert finalist["members"][2]["relative_mev_per_atom"] == pytest.approx(3.880, abs=1e-3)
    assert selection["warnings"] == []


def test_matcher_groups_the_pilot_candidates(monkeypatch):
    monkeypatch.setattr(finalists, "ENERGY_MARGIN_MEV_PER_ATOM", 1000.0)
    monkeypatch.setattr(finalists, "WARN_ABOVE_COUNT", 100)
    rows, structures = _pilot()
    selection = finalists.select_finalists(rows, structures)
    assert [[member["key"] for member in row["members"]] for row in selection["finalists"]] == PILOT_GROUPS


def test_the_margin_is_inclusive_and_candidates_without_energy_are_ignored():
    structure = Structure(Lattice.cubic(4.08), ["Au"] * 4,
                          [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    other = Structure(Lattice.cubic(3.3), ["Au"] * 2, [[0, 0, 0], [0.5, 0.5, 0.5]])
    rows = [
        {"key": "a", "energy_ev_per_atom": -3.0},
        {"key": "b", "energy_ev_per_atom": -2.995},  # exactly 5 meV/atom above: a finalist
        {"key": "c", "energy_ev_per_atom": -2.9949},  # outside: needs no structure
        {"key": "d", "energy_ev_per_atom": None},
    ]
    selection = finalists.select_finalists(rows, {"a": structure, "b": other})
    assert [row["key"] for row in selection["finalists"]] == ["a", "b"]
    assert selection["finalists"][1]["relative_mev_per_atom"] == 5.0


def test_a_missing_structure_within_the_margin_is_refused():
    with pytest.raises(ValueError, match="No structure"):
        finalists.select_finalists([{"key": "a", "energy_ev_per_atom": -1.0}], {})


def test_no_energies_select_nothing():
    selection = finalists.select_finalists([{"key": "a", "energy_ev_per_atom": None}], {})
    assert selection["finalists"] == []
    assert selection["warnings"]


def test_many_finalists_are_warned_about_and_never_truncated(monkeypatch):
    monkeypatch.setattr(finalists, "WARN_ABOVE_COUNT", 3)
    structures = {
        "sc": Structure(Lattice.cubic(2.7), ["Au"], [[0, 0, 0]]),
        "bcc": Structure(Lattice.cubic(3.3), ["Au"] * 2, [[0, 0, 0], [0.5, 0.5, 0.5]]),
        "fcc": Structure(Lattice.cubic(4.1), ["Au"] * 4, [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]),
        "hcp": Structure(Lattice.hexagonal(2.9, 4.7), ["Au"] * 2, [[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]]),
        "diamond": Structure(Lattice.cubic(6.0), ["Au"] * 2, [[0, 0, 0], [0.25, 0.25, 0.25]]),
    }
    rows = [{"key": key, "energy_ev_per_atom": -3.0 + 1e-4 * n} for n, key in enumerate(structures)]
    selection = finalists.select_finalists(rows, structures)
    assert [row["key"] for row in selection["finalists"]] == list(structures)
    [warning] = selection["warnings"]
    assert "5 distinct structures" in warning and "all are finalists" in warning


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
    assert requested == [("results1", sorted(ids[k] for k in ("g2_n13", "g2_n15", "g2_n18")))]
    [finalist] = selection["finalists"]
    assert finalist["key"] == ("results1", ids["g2_n15"])
    assert selection["warnings"] == ["a summary warning"]


def test_selection_record():
    record = finalists.selection_record()
    assert record["policy_id"] == "bmd_compute.structure_search_finalist_selection"
    assert record["energy_margin_mev_per_atom"] == 5.0
    assert record["truncation"] == "never"
    assert record["deduplication"]["tolerances"] == {"ltol": 0.1, "stol": 0.2, "angle_tol": 3.0}
    assert record["lab_decision"]["date"] == "2026-12-16"
