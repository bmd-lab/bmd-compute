"""The electronic band path in the Methods text follows the evidence (spec gap 2, lab decision 26 Dec 2026).

The Setyawan–Curtarolo convention is named only when the recorded pymatgen-core and atomate2 versions are
in the rule's verified range and no KPOINTS label contradicts it; the band stage's starting cell is then
compared with the convention's standard primitive cell (``publication_methods.standard_cell``).
"""

from __future__ import annotations

import copy
import gzip
import inspect
import re
from importlib import metadata

import pytest

from publication_methods import evidence as ev
from publication_methods.registry import load_registry, method_applies, registry_problems
from publication_methods.render import build_methods
from publication_methods.standard_cell import sc_standard_cell_check
from test_methods import STATIC, vasprun_header_xml

PINNED = {"pymatgen-core": "2026.7.16", "atomate2": "0.1.5", "spglib": "2.7.0"}
BAND = {"ENCUT": 620.0, "EDIFF": 1e-06, "ISMEAR": 0, "SIGMA": 0.05, "ISPIN": 1, "ICHARG": 11, "NSW": 0}
SI_LATTICE = [[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]
SI_COORDS = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
LINE_KPOINTS = """Line_mode KPOINTS file
20
Line_mode
Reciprocal
0.0 0.0 0.0 ! \\Gamma
0.5 0.0 0.5 ! X

0.5 0.0 0.5 ! X
0.5 0.25 0.75 ! W
"""
EXPLICIT_KPOINTS = """Hybrid run along symmetry lines
4
Reciprocal
0.0 0.0 0.0 1 None
0.5 0.5 0.5 0 \\Gamma
0.25 0.25 0.25 0
0.5 0.0 0.5 0 X
"""


def _with_initial_structure(xml: str, lattice=SI_LATTICE, coords=SI_COORDS) -> str:
    block = (' <structure name="initialpos" >\n  <crystal>\n   <varray name="basis" >\n'
             + "".join(f"    <v> {a:16.8f} {b:16.8f} {c:16.8f} </v>\n" for a, b, c in lattice)
             + '   </varray>\n   <i name="volume">     40.0 </i>\n   <varray name="rec_basis" >\n'
             + "".join("    <v>       0.1       0.1       0.1 </v>\n" for _ in range(3))
             + '   </varray>\n  </crystal>\n  <varray name="positions" >\n'
             + "".join(f"   <v> {a:16.8f} {b:16.8f} {c:16.8f} </v>\n" for a, b, c in coords)
             + "  </varray>\n </structure>\n")
    return xml.replace(" <calculation>", block + " <calculation>", 1)


def _band_run(tmp_path, *, kpoints_text=LINE_KPOINTS, gz=False, structure=True):
    (tmp_path / "s1").mkdir()
    (tmp_path / "s2").mkdir()
    (tmp_path / "s1" / "vasprun.xml").write_text(vasprun_header_xml(STATIC), encoding="utf-8")
    band = vasprun_header_xml(BAND, kpoints=("listgenerated", (20, 20, 20)))
    (tmp_path / "s2" / "vasprun.xml").write_text(_with_initial_structure(band) if structure else band, encoding="utf-8")
    if kpoints_text is not None:
        if gz:
            (tmp_path / "s2" / "KPOINTS.gz").write_bytes(gzip.compress(kpoints_text.encode()))
        else:
            (tmp_path / "s2" / "KPOINTS").write_text(kpoints_text, encoding="utf-8")
    return ev.collect_methods_evidence({"run_dir": str(tmp_path), "stages": [
        {"index": 1, "stage_type": "static", "theory": "pbe", "modifiers": [], "dir": str(tmp_path / "s1")},
        {"index": 2, "stage_type": "band_structure", "theory": "pbe", "modifiers": [], "dir": str(tmp_path / "s2")}]})


def _methods(evidence, versions=PINNED, check=None):
    spec = {"runtime_parity": {"packages": versions}} if versions else None
    return build_methods(evidence, result={"status": "success"}, submission_spec=spec,
                         cell_check=check or (lambda structure, recorded: {"status": "matches"}))


# -- evidence -------------------------------------------------------------------------------------------


def test_band_stage_evidence_has_the_starting_cell_and_the_line_mode_labels(tmp_path):
    evidence = _band_run(tmp_path)
    band = evidence["stages"][1]
    structure = band["vasp"]["initial_structure"]
    assert structure == {"available": True, "lattice": SI_LATTICE, "species": ["Si", "Si"], "frac_coords": SI_COORDS}
    assert band["kpoints_labels"] == {"source": "KPOINTS", "available": True, "style": "line",
                                      "labels": ["W", "X", "\\Gamma"]}
    assert "initial_structure" not in evidence["stages"][0]["vasp"]  # only band stages carry the cell
    assert "kpoints_labels" not in evidence["stages"][0]


def test_explicit_zero_weight_labels_are_read_from_a_gzipped_kpoints(tmp_path):
    band = _band_run(tmp_path, kpoints_text=EXPLICIT_KPOINTS, gz=True)["stages"][1]
    assert band["kpoints_labels"]["labels"] == ["X", "\\Gamma"]  # "None" and unlabelled points skipped
    assert band["kpoints_labels"]["style"] == "explicit"


def test_missing_kpoints_and_starting_cell_are_reported_not_assumed(tmp_path):
    band = _band_run(tmp_path, kpoints_text=None, structure=False)["stages"][1]
    assert band["kpoints_labels"]["available"] is False and "not found" in band["kpoints_labels"]["problem"]
    assert band["vasp"]["initial_structure"]["available"] is False


# -- registry -------------------------------------------------------------------------------------------


def test_the_band_path_rule_is_version_gated():
    assert method_applies("electronic_kpath", PINNED)["status"] == "mapped"
    assert method_applies("electronic_kpath", {**PINNED, "pymatgen-core": "2027.1.1"})["status"] == "unmapped"
    unrecorded = method_applies("electronic_kpath", {"atomate2": "0.1.5"})
    assert unrecorded == {"status": "unrecorded", "missing": ["pymatgen-core"]}
    assert method_applies("pbe", {})["status"] == "universal"


def test_an_applies_range_needs_a_minimum_version_and_a_source():
    registry = copy.deepcopy(load_registry())
    rule = registry["methods"]["electronic_kpath"]
    rule["applies"] = [{"requires": {"pymatgen-core": {"max": "2026.7.16"}}}]
    problems = registry_problems(registry, None)
    assert any("without a minimum version" in p for p in problems)
    assert any("without the source" in p for p in problems)
    rule["label_vocabulary"] = {"labels": []}
    assert any("label_vocabulary needs labels" in p for p in registry_problems(registry, None))


def test_the_label_vocabulary_is_pymatgen_cores_setyawan_curtarolo_labels():
    if metadata.version("pymatgen-core") != PINNED["pymatgen-core"]:
        pytest.skip("the vocabulary was read from pymatgen-core 2026.7.16")
    from pymatgen.symmetry import kpath

    source = inspect.getsource(kpath.KPathSetyawanCurtarolo)
    labels = sorted({key.replace("\\\\", "\\") for key in re.findall(r'"([^"]+)":\s*np\.array', source)})
    assert load_registry()["methods"]["electronic_kpath"]["label_vocabulary"]["labels"] == labels


# -- text -----------------------------------------------------------------------------------------------


def test_pinned_versions_and_a_standard_cell_name_the_convention_without_notes(tmp_path):
    methods = _methods(_band_run(tmp_path))
    assert ("The PBE band structure was computed non-self-consistently from the converged charge density along "
            "the high-symmetry path of Setyawan and Curtarolo [") in methods["paragraphs"][1]
    assert "setyawan2010_kpath" in methods["bibtex"]
    assert not any("band-path" in n or "standard primitive" in n for n in methods["notes"])


def test_a_cell_that_is_not_the_standard_primitive_is_flagged(tmp_path):
    methods = _methods(_band_run(tmp_path), check=lambda structure, recorded: {
        "status": "differs", "versions": {"pymatgen-core": "2026.7.16", "spglib": "2.7.0"}})
    assert "Setyawan and Curtarolo [" in methods["paragraphs"][1]
    assert any("is not the Setyawan–Curtarolo standard primitive cell (pymatgen-core 2026.7.16, spglib 2.7.0)" in n
               for n in methods["notes"])
    assert methods["status"] == "review"


def test_an_unchecked_cell_says_why(tmp_path):
    methods = _methods(_band_run(tmp_path), check=lambda structure, recorded: {
        "status": "unchecked", "reason": "the comparison needs the recorded spglib 2.7.0 (this service has 2.6.0)"})
    assert any("could not be checked: the comparison needs the recorded spglib 2.7.0" in n for n in methods["notes"])


@pytest.mark.parametrize("versions, expected", [
    (None, "the atomate2 and pymatgen-core versions were not recorded"),
    ({**PINNED, "pymatgen-core": "2027.1.1"}, "pymatgen-core 2027.1.1 has no verified band-path record"),
])
def test_without_verified_versions_no_convention_is_named_or_cited(tmp_path, versions, expected):
    calls = []
    methods = _methods(_band_run(tmp_path), versions=versions,
                       check=lambda structure, recorded: calls.append(1) or {"status": "matches"})
    assert "along a high-symmetry k-point path, using" in methods["paragraphs"][1]
    assert "Setyawan" not in methods["text"] and "setyawan2010_kpath" not in methods["bibtex"]
    assert any(expected in n for n in methods["notes"])
    assert calls == []  # no convention named, so no standard-cell question


def test_a_label_outside_the_convention_suppresses_it(tmp_path):
    hinuma_like = LINE_KPOINTS.replace("! W", "! GAMMA")
    methods = _methods(_band_run(tmp_path, kpoints_text=hinuma_like))
    assert "Setyawan" not in methods["text"]
    assert any("(GAMMA) are not Setyawan–Curtarolo labels" in n for n in methods["notes"])


def test_without_kpoints_labels_the_version_gate_decides(tmp_path):
    methods = _methods(_band_run(tmp_path, kpoints_text=None))
    assert "Setyawan and Curtarolo [" in methods["paragraphs"][1]


# -- the standard-cell comparison (pymatgen-core's own) -----------------------------------------------------


def _standard_si():
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    conventional = Structure.from_spacegroup("Fd-3m", Lattice.cubic(5.43), ["Si"], [[0, 0, 0]])
    return SpacegroupAnalyzer(conventional).get_primitive_standard_structure(international_monoclinic=False)


def _record(structure):
    return {"available": True, "lattice": structure.lattice.matrix.tolist(),
            "species": [site.specie.symbol for site in structure], "frac_coords": structure.frac_coords.tolist()}


def test_the_standard_primitive_cell_matches_and_a_permuted_cell_differs():
    standard = _standard_si()
    installed = {"pymatgen-core": "x", "spglib": "y"}
    recorded = {"pymatgen-core": "x", "spglib": "y"}
    assert sc_standard_cell_check(_record(standard), recorded, installed)["status"] == "matches"
    permuted = _record(standard)
    permuted["lattice"] = [permuted["lattice"][i] for i in (1, 2, 0)]
    permuted["frac_coords"] = [[c[1], c[2], c[0]] for c in permuted["frac_coords"]]
    assert sc_standard_cell_check(permuted, recorded, installed) == {
        "status": "differs", "versions": {"pymatgen-core": "x", "spglib": "y"}}


def test_the_comparison_needs_the_recorded_versions_and_a_recorded_cell():
    record = _record(_standard_si())
    installed = {"pymatgen-core": "2026.7.16", "spglib": "2.6.0"}
    mismatch = sc_standard_cell_check(record, PINNED, installed)
    assert mismatch["status"] == "unchecked" and "spglib 2.7.0 (this service has 2.6.0)" in mismatch["reason"]
    assert sc_standard_cell_check(record, {"pymatgen-core": "2026.7.16"}, installed)["status"] == "unchecked"
    assert sc_standard_cell_check({"available": False}, PINNED, PINNED)["status"] == "unchecked"
    broken = {**record, "frac_coords": [[0.0, 0.0]]}
    assert sc_standard_cell_check(broken, PINNED, PINNED)["reason"].startswith("the comparison failed")
