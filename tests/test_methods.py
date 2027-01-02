"""Methods Generation M1: evidence, citation registry, rendering and the results integration."""

from __future__ import annotations

import ast
import copy
import io
import json
import re
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from publication_methods import evidence as ev
from publication_methods.context import clear_methods_cache, methods_context, with_methods
from publication_methods.registry import (
    LOCK_PATH,
    REGISTRY_PATH,
    load_registry,
    lock_payload,
    method_references,
    registry_problems,
    software_guidance,
)
from publication_methods.render import build_methods

ROOT = Path(__file__).resolve().parents[1]
SI_PHONONS = ROOT / "tests" / "fixtures" / "phonons" / "si"
SI_POTCAR = "PAW_PBE Si 05Jan2001"


def _i(name, value, kind=None):
    attr = f' type="{kind}"' if kind else ""
    return f'  <i{attr} name="{name}">{value}</i>'


def vasprun_header_xml(incar: dict, *, version="6.4.1", kpoints=("Gamma", (8, 8, 8)), explicit=None,
                       potcars=((2, "Si", SI_POTCAR),), gzip_tail=False) -> str:
    """A vasprun.xml as VASP writes it, up to and including the start of the first ionic step."""

    def typed(value):
        if isinstance(value, bool):
            return "logical", " T  " if value else " F  "
        if isinstance(value, int):
            return "int", f"     {value}"
        if isinstance(value, float):
            return None, f"    {value:.8f}"
        if isinstance(value, list):
            return "list", value
        return "string", value

    incar_lines, parameter_lines = [], []
    for name, value in incar.items():
        kind, text = typed(value)
        if kind == "list":
            vtype = ' type="int"' if all(isinstance(v, int) for v in value) else ""
            line = f'  <v{vtype} name="{name}">' + " ".join(f"{v}" for v in value) + "</v>"
        else:
            line = _i(name, text, kind)
        incar_lines.append(line)
        parameter_lines.append("  " + line)
    if explicit is None:
        style, divisions = kpoints
        kpoint_block = (
            f' <kpoints>\n  <generation param="{style}">\n'
            f'   <v type="int" name="divisions">' + " ".join(f"{d:8d}" for d in divisions) + "</v>\n"
            '   <v name="usershift">      0.00000000      0.00000000      0.00000000 </v>\n'
            "  </generation>\n"
            '  <varray name="kpointlist" >\n   <v>       0.00000000       0.00000000       0.00000000 </v>\n  </varray>\n'
            '  <varray name="weights" >\n   <v>       1.00000000 </v>\n  </varray>\n </kpoints>\n'
        )
    else:
        weighted, zero = explicit
        points = "".join("   <v>       0.00000000       0.00000000       0.00000000 </v>\n" for _ in range(weighted + zero))
        weights = "".join("   <v>       0.10000000 </v>\n" for _ in range(weighted)) + "".join(
            "   <v>       0.00000000 </v>\n" for _ in range(zero))
        kpoint_block = (f' <kpoints>\n  <varray name="kpointlist" >\n{points}  </varray>\n'
                        f'  <varray name="weights" >\n{weights}  </varray>\n </kpoints>\n')
    atomtypes = "".join(
        f"    <rc><c>{count:4d}</c><c>{element:2s}</c><c>     28.08500000</c><c>      4.00000000</c><c>  {title}                  </c></rc>\n"
        for count, element, title in potcars
    )
    return (
        '<?xml version="1.0" encoding="ISO-8859-1"?>\n<modeling>\n <generator>\n'
        '  <i name="program" type="string">vasp </i>\n'
        f'  <i name="version" type="string">{version}  </i>\n'
        '  <i name="subversion" type="string">05Apr23 (build Jun 06 2023) complex  parallel </i>\n'
        " </generator>\n <incar>\n" + "\n".join(incar_lines) + "\n </incar>\n"
        + kpoint_block
        + ' <parameters>\n  <separator name="electronic" >\n' + "\n".join(parameter_lines)
        + '\n   <separator name="electronic exchange-correlation" >\n    <i type="string" name="GGA">--</i>\n'
        '    <i type="string" name="METAGGA">--</i>\n   </separator>\n  </separator>\n </parameters>\n'
        ' <atominfo>\n  <atoms>       2 </atoms>\n  <array name="atoms" >\n   <set>\n'
        "    <rc><c>Si</c><c>   1</c></rc>\n    <rc><c>Si</c><c>   1</c></rc>\n   </set>\n  </array>\n"
        '  <array name="atomtypes" >\n   <set>\n' + atomtypes + "   </set>\n  </array>\n </atominfo>\n"
        ' <calculation>\n  <scstep>\n   <energy>\n    <i name="e_fr_energy">   -10.0 </i>\n'
        # A vasprun.xml of a running or interrupted job: no closing tags after the first step.
    )


PASS_1 = {"PREC": "accurate", "ENCUT": 250.0, "EDIFF": 1e-06, "EDIFFG": -0.01, "IBRION": 2, "ISIF": 3, "NSW": 99,
          "ISMEAR": 0, "SIGMA": 0.2, "ISPIN": 1, "ALGO": "Fast", "LASPH": True, "LREAL": False}
PASS_2 = {**PASS_1, "EDIFF": 1e-07, "EDIFFG": -0.001}
PHONON_FORCES = {"PREC": "accurate", "ENCUT": 700.0, "EDIFF": 1e-07, "IBRION": -1, "NSW": 0, "ISMEAR": 0,
                 "SIGMA": 0.05, "ISPIN": 1, "LASPH": True, "LREAL": False}
STATIC = {"ENCUT": 620.0, "EDIFF": 1e-06, "ISMEAR": -5, "SIGMA": 0.05, "ISPIN": 1, "NSW": 0}

SI_PHONOPY_WRITER = ROOT / "tests" / "fixtures" / "phonons" / "si_phonopy_writer" / "phonopy.yaml"


def write_si_phonon_run(root: Path, *, phonopy_version: str | None = None, runtime: bool = True) -> dict:
    """A completed Si phonon run (relax pass 1, pass 2, phonon forces) as the collector sees it."""

    run_dir = root / "si_phonons-20261001-120000"
    for name, incar in (("stage_01", PASS_1), ("stage_02", PASS_2)):
        (run_dir / name).mkdir(parents=True)
        (run_dir / name / "vasprun.xml").write_text(vasprun_header_xml(incar), encoding="utf-8")
    force_dir = run_dir / "stage_03" / "run_phonon_displacements" / "phonon_static_1_of_1"
    force_dir.mkdir(parents=True)
    (force_dir / "vasprun.xml").write_text(
        vasprun_header_xml(PHONON_FORCES, kpoints=("Gamma", (3, 3, 3))), encoding="utf-8")
    analysis = run_dir / "stage_03" / "generate_frequencies_eigenvectors"
    analysis.mkdir(parents=True)
    record = SI_PHONOPY_WRITER.read_text(encoding="utf-8")
    if phonopy_version:
        record = record.replace('version: "4.8.1"', f'version: "{phonopy_version}"')
    (analysis / "phonopy.yaml").write_text(record, encoding="utf-8")
    (analysis / "phonon_dos.yaml").write_text((SI_PHONONS / "phonon_dos.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    if runtime:
        (run_dir / "runtime_environment.json").write_text(json.dumps({
            "schema": "bmd_compute.runtime_environment", "status": "passed",
            "runtime_packages": {"atomate2": "0.1.5", "pymatgen": "2026.5.4", "pymatgen-core": "2026.7.16",
                                 "spglib": "2.7.0", "phonopy": "4.8.1", "seekpath": "2.1.0"},
            "supporting_packages": {"numpy": "2.5.1"}, "python": {"version": "3.12.4"},
        }), encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "stages": [
            {"index": 1, "stage_type": "relax", "theory": "pbe", "modifiers": [], "dir": str(run_dir / "stage_01")},
            {"index": 2, "stage_type": "relax", "theory": "pbe", "modifiers": [], "dir": str(run_dir / "stage_02")},
            {"index": 3, "stage_type": "phonon_forces", "theory": "pbe", "modifiers": [], "dir": str(run_dir / "stage_03")},
        ],
        "phonopy_yaml": str(analysis / "phonopy.yaml"),
        "phonon_dos": str(analysis / "phonon_dos.yaml"),
    }


SI_RELAXATION = {"status": "available", "stage_index": 2, "ionic_steps": 3,
                 "vasp_reported": {"converged_ionic": True, "converged_electronic": True},
                 "cell_change": {"final": {"a": 3.839590, "b": 3.839590, "c": 3.839590,
                                           "alpha": 60.0, "beta": 60.0, "gamma": 60.0}}}

SI_CONVERGENCE = {
    "status": "accepted", "accepted_stage": "initial", "accepted_encut": 250,
    "policy": {"initial_encut": 250, "refinement_encut": 400, "probe_encut": 700, "max_refinements": 1,
               "acceptance": {"max_force_ev_a": 0.001, "max_abs_pressure_kbar": 1, "max_abs_stress_component_kbar": 2}},
    "attempts": [{"role": "initial", "probe_encut": 700, "probe_max_force_ev_a": 0.0, "probe_pressure_kbar": -0.31,
                  "probe_max_stress_kbar": 0.31, "decision": "accept"}],
}


def si_phonon_methods(tmp_path, **kwargs):
    context = write_si_phonon_run(tmp_path, **kwargs)
    evidence = ev.collect_methods_evidence(context)
    result = {"status": "success", "geometry_convergence": SI_CONVERGENCE, "geometry_relaxation": SI_RELAXATION,
              "visualizations": [{"title": "Phonon Band Structure"}]}
    return build_methods(evidence, result=result), evidence


# Registry ---------------------------------------------------------------------------------------


def test_registry_loads_and_matches_its_lock():
    registry = load_registry()
    assert registry_problems(registry, json.loads(LOCK_PATH.read_text(encoding="utf-8"))) == []


def test_a_verified_entry_cannot_change_without_the_lock():
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    lock = lock_payload(registry)
    registry["references"]["togo2023_jpcm"]["volume"] = "36"
    assert any("togo2023_jpcm" in p and "lock" in p for p in registry_problems(registry, lock))


PENDING_REFERENCES = {  # docs/methods-gaps-spec.md section 8: candidates not yet verified, cited by no rule
    "jain2013_mp", "ong2015_mpapi", "ong2010_olivine", "wang2006_ggau", "jain2011_ggau",
    # docs/r2scan-standard-spec.md section 6: waited for by the r2SCAN rules (pending_cite) or the limitations text
    # (ehlert2021_r2scan_d4 was removed with d3_bj_r2scan in r2SCAN spec PR 7: no dispersion, section 4.2)
    "kingsbury2022_r2scan_workflow", "kingsbury2022_mixing", "fu2018_scan_magnetism",
    "mejiarodriguez2020_metagga_solids", "swathilakshmi2023_r2scan_tmo", "saigautam2018_scan_tmo",
    "kothakonda2023_r2scan_stability",
    # perdew2008_pbesol (pending since r2SCAN spec PR 7) was verified against the APS page
    # on 1 Jan 2027 with the PBEsol base (spec section 13), and is cited.
}


def test_every_registered_reference_is_verified_or_pending_and_guidance_cites_only_verified_entries():
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    statuses = {key: entry["status"] for key, entry in registry["references"].items()}
    assert {key for key, status in statuses.items() if status == "pending"} == PENDING_REFERENCES
    assert set(statuses.values()) == {"verified", "pending"}
    for key, entry in registry["references"].items():
        if entry["status"] == "verified":
            assert entry["verified"]["source"] and entry["verified"]["date"], key
        else:
            assert set(entry) == {"status", "label", "doi_candidate"}, key
    cited = {key for software in registry["software"].values() for rule in software["guidance"] for key in rule["cite"]}
    cited |= {key for method in registry["methods"].values() for key in method.get("cite", [])}
    assert not cited & PENDING_REFERENCES
    waiting = {key for method in registry["methods"].values() for key in method.get("pending_cite", [])}
    assert waiting <= PENDING_REFERENCES
    registry["references"]["perdew1996_pbe"] = {"status": "pending", "label": "PBE", "doi_candidate": "10.1103/x"}
    registry["software"]["phonopy"]["guidance"][0]["cite"].append("perdew1996_pbe")
    assert any("unverified reference perdew1996_pbe" in p for p in registry_problems(registry, lock_payload(registry)))
    registry["methods"]["pbe"] = {"description": "x", "cite": []}
    assert any("method pbe: no reference" in p for p in registry_problems(registry, lock_payload(registry)))


@pytest.mark.parametrize(
    "version, status, cite",
    [
        ("4.8.1", "mapped", ["togo2023_jpcm", "togo2023_jpsj"]),
        ("2.20.0", "mapped", ["togo2023_jpcm", "togo2023_jpsj"]),
        ("4.11.0", "mapped", ["togo2023_jpcm", "togo2023_jpsj"]),
        ("2.19.1", "mapped", ["togo2015_scripta", "togo2023_jpsj"]),
        ("2.17.2", "mapped", ["togo2015_scripta", "togo2023_jpsj"]),
        ("2.17.1", "mapped", ["togo2015_scripta"]),
        ("2.15.0", "mapped", ["togo2015_scripta"]),
        ("2.14.0", "unmapped", []),
        ("4.12.0", "unmapped", []),
        ("4.8.1.dev3+g1234", "unmapped", []),
        (None, "unrecorded", []),
    ],
)
def test_phonopy_citation_follows_the_recorded_version(version, status, cite):
    guidance = software_guidance("phonopy", version)
    assert guidance["status"] == status
    assert guidance["cite"] == cite


def test_vasp_guidance_applies_to_any_recorded_version():
    assert software_guidance("vasp", "6.4.1")["status"] == "mapped"
    assert len(software_guidance("vasp", None)["cite"]) == 7


# Evidence -----------------------------------------------------------------------------------------


def test_evidence_module_is_self_contained_stdlib():
    source = (ROOT / "publication_methods" / "evidence.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert imported <= {"gzip", "json", "math", "os", "re", "xml"}
    assert not any(isinstance(node, ast.ImportFrom) for node in ast.walk(tree))
    top = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign)) and hasattr(n, "name")]
    assert all(name.startswith(("methods_", "_methods_", "collect_methods")) for name in top)


def test_vasprun_header_reads_executed_settings_and_stops_before_ionic_steps(tmp_path):
    path = tmp_path / "vasprun.xml"
    path.write_text(vasprun_header_xml(PASS_2), encoding="utf-8")
    header = ev.methods_vasprun_header(str(path))
    assert header["available"] is True
    assert header["generator"]["version"] == "6.4.1"
    assert header["incar"]["ENCUT"] == 250.0 and header["incar"]["EDIFFG"] == -0.001
    assert header["incar"]["LASPH"] is True and header["incar"]["ISIF"] == 3
    assert header["parameters"]["GGA"] == "--"
    assert header["kpoints"] == {"style": "Gamma", "divisions": [8, 8, 8], "usershift": [0.0, 0.0, 0.0],
                                 "count": 1, "zero_weight_count": 0}
    assert header["potcars"] == [{"element": "Si", "titel": SI_POTCAR}]


def test_vasprun_header_reports_missing_and_unreadable_files(tmp_path):
    assert ev.methods_vasprun_header(str(tmp_path / "vasprun.xml"))["problem"] == "vasprun.xml was not found"
    (tmp_path / "vasprun.xml").write_text("<modeling><generator>", encoding="utf-8")
    assert "could not be read" in ev.methods_vasprun_header(str(tmp_path / "vasprun.xml"))["problem"]


def test_vasprun_header_reads_a_gzipped_file(tmp_path):
    import gzip

    with gzip.open(tmp_path / "vasprun.xml.gz", "wt", encoding="utf-8") as handle:
        handle.write(vasprun_header_xml(PASS_1))
    assert ev.methods_vasprun_header(str(tmp_path / "vasprun.xml"))["incar"]["EDIFF"] == 1e-06


def test_phonopy_yaml_header_of_the_si_fixture():
    record = ev.methods_phonopy_yaml_evidence(str(SI_PHONONS / "phonopy.yaml"))
    assert record["version"] == "4.8.1"
    assert record["symmetry_tolerance"] == 1e-05
    assert record["supercell_matrix"] == [[-2, 2, 2], [2, -2, 2], [2, 2, -2]]
    assert record["atoms"] == {"primitive_cell": 2}
    assert record["displacement_count"] is None


def test_phonon_evidence_of_a_complete_run(tmp_path):
    evidence = ev.collect_methods_evidence(write_si_phonon_run(tmp_path))
    phonopy = evidence["phonopy"]
    assert phonopy["atoms"] == {"primitive_cell": 2, "unit_cell": 2, "supercell": 64}
    assert phonopy["displacement_count"] == 1  # one entry; its 64 force rows are not displacements
    assert phonopy["displacement_amplitudes_angstrom"] == [0.01]
    assert phonopy["supercell_lattice"] == {"a": 10.86, "b": 10.86, "c": 10.86, "alpha": 90.0, "beta": 90.0, "gamma": 90.0}
    assert evidence["phonon_dos"]["method"] == "Tetrahedron method"
    forces = evidence["stages"][2]
    assert forces["force_calculations"] == 1 and forces["force_calculations_declared"] == [1]
    assert forces["vasp"]["incar"]["ENCUT"] == 700.0
    assert evidence["runtime"]["packages"]["phonopy"] == "4.8.1"


# Rendering ----------------------------------------------------------------------------------------


def test_si_phonon_methods_text(tmp_path):
    methods, _ = si_phonon_methods(tmp_path)
    general, geometry, phonons = methods["paragraphs"]
    assert general.startswith(
        "Density functional theory calculations were performed with the plane-wave code VASP 6.4.1 [1–7], using the projector "
        f"augmented-wave (PAW) method [7, 8] with the {SI_POTCAR} dataset."
    )
    assert "Perdew, Burke and Ernzerhof (PBE) [9]." in general
    assert "atomate2 0.1.5 [10]" in general and "pymatgen 2026.5.4 (pymatgen-core 2026.7.16) [11]" in general
    assert "spin" not in general
    assert geometry == (
        "The structure was relaxed in two successive passes. In the first, the ionic positions, cell shape and cell volume "
        "were optimised with the conjugate-gradient algorithm, using a plane-wave cutoff of 250 eV, a Γ-centred 8 × 8 × 8 "
        "k-point mesh and Gaussian smearing of 0.2 eV, with convergence criteria of 10⁻⁶ eV for the electronic "
        "self-consistency and 0.01 eV Å⁻¹ for the residual forces. The second pass started from the resulting structure "
        "with the same settings and convergence criteria of 10⁻⁷ eV for the electronic self-consistency and 0.001 eV Å⁻¹ "
        "for the residual forces. In the final relaxation, the last electronic cycle converged and the ionic relaxation "
        "ended after 3 steps, before the limit of 99 steps set by NSW. The relaxed geometry was then checked by a single-point calculation at a plane-wave cutoff of 700 eV, "
        "which gave a maximum residual force of 0 eV Å⁻¹, a hydrostatic pressure of −0.31 kbar and a largest stress "
        "component of 0.31 kbar (acceptance limits 0.001 eV Å⁻¹, 1 kbar and 2 kbar)."
    )
    assert phonons == (
        "Harmonic phonons were calculated by the finite-displacement method with Phonopy 4.8.1 [12, 13]. Atomic "
        "displacements of 0.01 Å were applied in a 64-atom supercell (a = b = c = 10.86 Å; α = β = γ = 90°), built from "
        "the relaxed cell with the supercell matrix [[−2, 2, 2], [2, −2, 2], [2, 2, −2]]. Phonopy generated a single "
        "displacement, and one force calculation was performed for it. The forces were calculated with PBE using a "
        "plane-wave cutoff of 700 eV, a Γ-centred 3 × 3 × 3 k-point mesh and Gaussian smearing of 0.05 eV, with an "
        "electronic convergence criterion of 10⁻⁷ eV. Phonon dispersions were evaluated along the high-symmetry path of "
        "Hinuma et al. [14], generated with SeeK-path 2.1.0 [14, 15], and the phonon density of states with the "
        "tetrahedron method. Phonopy used a symmetry tolerance of 10⁻⁵ Å."
    )
    assert "Plotly" not in methods["text"] and "converged to" not in methods["text"]
    keys = [r["key"] for r in methods["references"]]
    assert keys == ["kresse1993_prb47", "kresse1993_prb48", "kresse1994_prb49", "kresse1994_jpcm6", "kresse1996_cms6",
                    "kresse1996_prb54", "kresse1999_prb59", "blochl1994_paw", "perdew1996_pbe", "ganose2025_atomate2",
                    "ong2013_pymatgen", "togo2023_jpcm", "togo2023_jpsj", "hinuma2017_seekpath", "togo2018_spglib"]
    assert len(set(keys)) == len(keys)
    assert methods["references"][11]["text"] == (
        "A. Togo, L. Chaput, T. Tadano and I. Tanaka, Implementation strategies in phonopy and phono3py, "
        "J. Phys.: Condens. Matter 35, 353001 (2023). https://doi.org/10.1088/1361-648X/acd831")
    assert methods["references"][9]["text"].startswith("A. M. Ganose et al., Atomate2: modular workflows")


def test_si_bibtex_has_every_reference_and_the_text_needs_no_review(tmp_path):
    methods, _ = si_phonon_methods(tmp_path)
    assert methods["status"] == "complete" and methods["notes"] == []
    assert not any(r["pending"] for r in methods["references"])
    entries = re.findall(r"^@(\w+)\{(\w+),", methods["bibtex"], flags=re.M)
    assert [key for _, key in entries] == [r["key"] for r in methods["references"]]
    assert ("misc", "togo2018_spglib") in entries
    assert "pages = {1758--1775}" in methods["bibtex"]
    assert methods["bibtex"].count("{") == methods["bibtex"].count("}")
    assert methods["references"][7]["text"] == (
        "P. E. Blöchl, Projector augmented-wave method, Phys. Rev. B 50, 17953–17979 (1994). "
        "https://doi.org/10.1103/PhysRevB.50.17953")
    assert methods["references"][8]["text"] == (
        "J. P. Perdew, K. Burke and M. Ernzerhof, Generalized Gradient Approximation Made Simple, "
        "Phys. Rev. Lett. 77, 3865 (1996). https://doi.org/10.1103/PhysRevLett.77.3865")


def test_a_pending_reference_is_marked_and_left_out_of_the_bibtex(tmp_path, monkeypatch):
    import publication_methods.render as render

    registry = copy.deepcopy(load_registry())
    registry["references"]["perdew1996_pbe"] = {"status": "pending", "label": "Perdew, Burke and Ernzerhof (1996)",
                                                "doi_candidate": "10.1103/PhysRevLett.77.3865"}
    monkeypatch.setattr(render, "load_registry", lambda: registry)
    methods, _ = si_phonon_methods(tmp_path)
    pending = [r for r in methods["references"] if r["pending"]]
    assert [r["number"] for r in pending] == [9]
    assert pending[0]["text"] == "Reference pending verification: Perdew, Burke and Ernzerhof (1996)."
    assert methods["status"] == "review"
    assert any("[9]" in note and "pending verification" in note for note in methods["notes"])
    assert "perdew1996_pbe" not in methods["bibtex"]


def test_methods_text_is_deterministic_and_has_the_references(tmp_path):
    first, evidence = si_phonon_methods(tmp_path)
    second = build_methods(copy.deepcopy(evidence), result={"status": "success", "geometry_convergence": SI_CONVERGENCE,
                                                            "geometry_relaxation": SI_RELAXATION,
                                                            "visualizations": [{"title": "x"}]})
    assert first == second
    assert first["text"].split("\n\nReferences\n\n")[1].splitlines()[0].startswith("[1] G. Kresse and J. Hafner")
    cited = {int(n) for marker in re.findall(r"\[([\d, –]+)\]", "\n".join(first["paragraphs"]))
             for part in marker.split(", ") for n in _expand(part)}
    assert cited == set(range(1, len(first["references"]) + 1))


def _expand(part):
    if "–" in part:
        low, high = part.split("–")
        return range(int(low), int(high) + 1)
    return [part]


def test_an_unmapped_phonopy_version_is_flagged_not_guessed(tmp_path):
    methods, _ = si_phonon_methods(tmp_path, phonopy_version="5.0.0")
    phonons = methods["paragraphs"][2]
    assert "finite-displacement method with Phonopy 5.0.0." in phonons
    assert not {"togo2023_jpcm", "togo2023_jpsj", "togo2015_scripta"} & {r["key"] for r in methods["references"]}
    assert any("Phonopy 5.0.0 has no verified citation guidance" in n for n in methods["notes"])
    assert any("runtime record lists 4.8.1" in n for n in methods["notes"])


def test_versions_fall_back_to_the_prepared_record_and_are_otherwise_unrecorded(tmp_path):
    context = write_si_phonon_run(tmp_path, runtime=False)
    evidence = ev.collect_methods_evidence(context)
    unrecorded = build_methods(evidence, result={"status": "success"})
    assert "Calculations were set up and run with atomate2, with input generation and analysis by pymatgen." in unrecorded["paragraphs"][0]
    assert "Phonopy 4.8.1 [" in unrecorded["paragraphs"][2]  # from phonopy.yaml
    assert any("atomate2 version was not recorded" in n for n in unrecorded["notes"])
    prepared = build_methods(evidence, result={"status": "success"},
                             submission_spec={"runtime_parity": {"packages": {"atomate2": "0.1.5", "pymatgen": "2026.5.4"}}})
    assert "atomate2 0.1.5 [" in prepared["paragraphs"][0]


def test_hse06_soc_dft_u_and_d3_treatments_and_their_references(tmp_path):
    base = {"ENCUT": 620.0, "EDIFF": 1e-06, "ISMEAR": 0, "SIGMA": 0.05, "NSW": 0}
    static = {**base, "LHFCALC": True, "HFSCREEN": 0.2, "AEXX": 0.25, "LSORBIT": True, "IVDW": 12,
              "LDAU": True, "LDAUTYPE": 2, "LDAUL": [2, -1], "LDAUU": [5.3, 0.0], "LDAUJ": [0.0, 0.0]}
    (tmp_path / "s1").mkdir()
    (tmp_path / "s1" / "vasprun.xml").write_text(vasprun_header_xml(
        static, potcars=((1, "Ni", "PAW_PBE Ni_pv 06Sep2000"), (1, "O", "PAW_PBE O 08Apr2002"))), encoding="utf-8")
    evidence = ev.collect_methods_evidence({"run_dir": str(tmp_path), "stages": [
        {"index": 1, "stage_type": "static", "theory": "hse06", "modifiers": ["soc"], "dir": str(tmp_path / "s1")}]})
    methods = build_methods(evidence, result={"status": "success"})
    general = methods["paragraphs"][0]
    assert "HSE06 screened hybrid functional" in general
    assert "spin–orbit coupling (non-collinear)" in general
    assert "Dudarev et al. [" in general and "U_eff = 5.3 eV on Ni d" in general
    # 5.3 eV is not MP's Ni value (6.2 eV), so no source is claimed for it.
    assert "Materials Project GGA+U values" not in general
    assert "DFT-D3 dispersion correction with Becke–Johnson damping" in general
    assert "PAW_PBE Ni_pv 06Sep2000 and PAW_PBE O 08Apr2002 datasets" in general
    keys = {r["key"] for r in methods["references"]}
    assert {"heyd2003_hse", "heyd2006_hse_erratum", "krukau2006_hse06", "paier2006_hybrids_solids", "grimme2010_d3",
            "grimme2011_d3bj", "dudarev1998_dftu", "steiner2016_soc"} <= keys
    assert not any("spin" in n or "pending" in n for n in methods["notes"])
    assert "A self-consistent HSE06 static calculation was performed" in methods["paragraphs"][1]


def test_a_specified_theory_that_was_not_executed_is_flagged(tmp_path):
    (tmp_path / "s1").mkdir()
    (tmp_path / "s1" / "vasprun.xml").write_text(vasprun_header_xml(STATIC), encoding="utf-8")
    evidence = ev.collect_methods_evidence({"run_dir": str(tmp_path), "stages": [
        {"index": 1, "stage_type": "static", "theory": "hse06", "modifiers": [], "dir": str(tmp_path / "s1")}]})
    methods = build_methods(evidence, result={"status": "success"})
    assert any("specified as hse06 but executed with pbe" in n for n in methods["notes"])
    assert "tetrahedron method with Blöchl corrections [" in methods["paragraphs"][1]


def test_pbe_band_structure_path_and_explicit_hse_band_kpoints(tmp_path):
    (tmp_path / "s1").mkdir()
    (tmp_path / "s2").mkdir()
    (tmp_path / "s1" / "vasprun.xml").write_text(vasprun_header_xml(STATIC), encoding="utf-8")
    band = {"ENCUT": 620.0, "EDIFF": 1e-06, "ISMEAR": 0, "SIGMA": 0.05, "LHFCALC": True, "HFSCREEN": 0.2, "AEXX": 0.25}
    (tmp_path / "s2" / "vasprun.xml").write_text(vasprun_header_xml(band, explicit=(10, 40)), encoding="utf-8")
    evidence = ev.collect_methods_evidence({"run_dir": str(tmp_path), "stages": [
        {"index": 1, "stage_type": "static", "theory": "pbe", "modifiers": [], "dir": str(tmp_path / "s1")},
        {"index": 2, "stage_type": "band_structure", "theory": "hse06", "modifiers": [], "dir": str(tmp_path / "s2")}]})
    # The band-path convention is named only from recorded versions (tests/test_methods_band_path.py).
    pinned = {"runtime_parity": {"packages": {"pymatgen-core": "2026.7.16", "atomate2": "0.1.5", "spglib": "2.7.0"}}}
    methods = build_methods(evidence, result={"status": "success"}, submission_spec=pinned,
                            cell_check=lambda structure, versions: {"status": "matches"})
    assert "PBE (PBE) [" not in methods["paragraphs"][0]
    assert "for the static calculations" in methods["paragraphs"][0]
    assert "for the band-structure calculations" in methods["paragraphs"][0]
    assert ("The HSE06 band structure was computed self-consistently, with 40 zero-weight k-points along the "
            "high-symmetry path of Setyawan and Curtarolo [") in methods["paragraphs"][1]
    unrecorded = build_methods(evidence, result={"status": "success"})
    assert ("with 40 zero-weight k-points along a high-symmetry k-point path added to the weighted mesh"
            in unrecorded["paragraphs"][1])
    assert "Setyawan" not in unrecorded["text"]


def test_unreadable_outputs_give_no_methods_text(tmp_path):
    evidence = ev.collect_methods_evidence({"run_dir": str(tmp_path), "stages": [
        {"index": 1, "stage_type": "static", "theory": "pbe", "modifiers": [], "dir": str(tmp_path / "missing")}]})
    assert build_methods(evidence)["status"] == "unavailable"
    assert build_methods(None)["status"] == "unavailable"


# Integration --------------------------------------------------------------------------------------


def test_remote_evidence_script_runs_standalone_and_reads_the_run(tmp_path):
    import subprocess
    import sys

    from publication_methods.context import evidence_from_stdout, remote_evidence_source

    context = write_si_phonon_run(tmp_path)
    script = tmp_path / "evidence_script.py"
    script.write_text(remote_evidence_source(context), encoding="utf-8")
    # Isolated interpreter, no repository on the path: exactly what POWER receives.
    run = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, text=True, cwd=tmp_path, timeout=60)
    assert run.returncode == 0, run.stderr
    # One section for the run and one for each stage (item 31: no cap on the collector's output).
    assert run.stdout.count("__BMD_RESULTS_SECTION__ ") == 1 + len(context["stages"])
    evidence = evidence_from_stdout(run.stdout, context)
    assert evidence["phonopy"]["version"] == "4.8.1"
    assert evidence == json.loads(json.dumps(ev.collect_methods_evidence(context)))


def test_methods_context_for_the_recorded_stage_directories():
    from backend.calculations.models import WorkflowSpec

    spec = WorkflowSpec.from_dict({"stages": [
        {"stage_type": "relax", "theory": "pbe"}, {"stage_type": "relax", "theory": "pbe"},
        {"stage_type": "phonon_forces", "theory": "pbe"}]}) if hasattr(WorkflowSpec, "from_dict") else None
    if spec is None:
        pytest.skip("WorkflowSpec.from_dict is not available")
    location = {"run_dir": "/bmd/run/", "workflow_spec": spec, "output_dir": "/bmd/run/stage_02",
                "optional_result_file_paths": {"phonopy_yaml": "/bmd/run/stage_03/g/phonopy.yaml"}}
    context = methods_context(location, {"paths": {"stage_dirs": {"stage_01": "/elsewhere/stage_01"}}})
    assert [s["dir"] for s in context["stages"]] == ["/elsewhere/stage_01", "/bmd/run/stage_02", "/bmd/run/stage_03"]
    assert [s["stage_type"] for s in context["stages"]] == ["relax", "relax", "phonon_forces"]
    assert context["phonopy_yaml"] == "/bmd/run/stage_03/g/phonopy.yaml"
    # Only the stages that returned a VASP result are read (item 31); Phonopy outputs only with
    # the phonon stage.
    described = methods_context(location, None, {1, 2})
    assert [s["index"] for s in described["stages"]] == [1, 2] and "phonopy_yaml" not in described
    assert methods_context(location, None, set()) is None


def test_with_methods_never_breaks_a_result(monkeypatch):
    import publication_methods.context as context_module

    clear_methods_cache()
    failed = {"status": "failed"}
    assert with_methods(failed, {"job_id": "1"}) is failed
    assert with_methods(None, {"job_id": "1"}) is None

    def broken(*args, **kwargs):
        raise OSError("no connection")

    monkeypatch.setattr(context_module, "collect_evidence", broken)
    result = {"status": "success", "run_dir": "/r", "final_energy_ev": -1.0}
    assert with_methods(result, {"job_id": "1"}) == {"status": "success", "run_dir": "/r", "final_energy_ev": -1.0}


def test_an_ended_job_gets_methods_for_the_stages_that_returned_a_result(tmp_path, monkeypatch):
    """Item 31 (28 Dec 2026): Methods for every result an ended job returned, the job's state in the
    text, finished stages only; up to v1.11.0 (feb3628), successful results only."""

    import publication_methods.context as context_module

    context = write_si_phonon_run(tmp_path)
    evidence = ev.collect_methods_evidence({**context, "stages": context["stages"][:1]})
    asked = []

    def collect(monitoring, spec, **kwargs):
        asked.append(kwargs["described"])
        return evidence

    monkeypatch.setattr(context_module, "collect_evidence", collect)
    clear_methods_cache()
    statement = "VASP did not converge this stage (electronic: NELM reached); no result is provided"
    result = {"status": "no_result", "run_dir": "/r", "job_state": "TIMEOUT", "stage_execution": {"stages": [
        {"stage": 1, "stage_type": "relax", "outcome": {"status": "converged"}},
        {"stage": 2, "stage_type": "static", "outcome": {"status": "not_converged", "statement": statement}},
        {"stage": 3, "stage_type": "phonon_forces",
         "outcome": {"status": "not_finished", "reason": "vasprun.xml not written"}}]}}
    methods = with_methods(result, {"job_id": "7"})["methods"]
    assert asked == [{1}]
    assert methods["paragraphs"][-1] == (
        "The job did not complete: it reached its walltime (TIMEOUT); only the stages that returned a VASP "
        f"result are described. Stage 2 (static): {statement}. Stage 3 (phonon force) did not finish "
        "(vasprun.xml not written) and is not described.")
    assert "Phonopy" not in methods["text"]


def test_a_stage_returned_without_a_convergence_assessment_is_flagged_for_review(tmp_path):
    context = write_si_phonon_run(tmp_path)
    evidence = ev.collect_methods_evidence({**context, "stages": context["stages"][:1]})
    result = {"status": "success", "job_state": "COMPLETED", "stage_execution": {"stages": [
        {"stage": 1, "stage_type": "relax", "outcome": {"status": "not_assessed", "convergence_assessment": {
            "status": "not_assessed", "defect": True, "reason": "converged_ionic not reported"}}}]}}
    methods = build_methods(evidence, result=result)
    assert methods["status"] == "review"
    assert "Stage 1 (geometry optimisation): Convergence not assessed (BMD defect): converged_ionic not reported." \
        in methods["notes"]
    assert "did not complete" not in methods["text"]


def test_described_stages_follow_each_stage_outcome():
    from publication_methods.render import described_stages

    assert described_stages({"status": "success"}) is None
    assert described_stages({"status": "no_result", "outcome": {"status": "not_converged"}}) == set()
    stages = [{"stage": i, "outcome": {"status": status}} for i, status in
              enumerate(("converged", "not_assessed", "not_converged", "not_finished"), start=1)]
    assert described_stages({"status": "no_result", "stage_execution": {"stages": stages}}) == {1, 2}


def test_a_result_still_being_read_gets_no_methods_yet(monkeypatch):
    import publication_methods.context as context_module

    monkeypatch.setattr(context_module, "collect_evidence", lambda *a, **k: pytest.fail("read"))
    partial = {"status": "no_result", "run_dir": "/r", "not_parsed": [{"section": "stage:2"}]}
    assert with_methods(partial, {"job_id": "1"}) is partial


def test_the_evidence_reader_names_the_sections_that_did_not_arrive(tmp_path):
    from backend.remote import RemoteCommandResult
    from publication_methods.context import EVIDENCE_SILENCE_S, _stopped, received_sections

    context = write_si_phonon_run(tmp_path)
    full = ""
    for name in ev.methods_evidence_section_names(context):
        full += f"__BMD_RESULTS_SECTION__ {name}\n{{}}\n__BMD_RESULTS_SECTION_END__\n"
    cut = full[:full.index("__BMD_RESULTS_SECTION__ stage:2")]
    silent = RemoteCommandResult(command="evidence", returncode=-1, stdout=cut, metadata={"silence_timeout": True})
    with pytest.raises(RuntimeError, match=rf"did not return stage:2, stage:3 \(no output for {EVIDENCE_SILENCE_S} s\)"):
        received_sections(cut, ev.methods_evidence_section_names(context), stopped=_stopped(silent))
    assert set(received_sections(full, ev.methods_evidence_section_names(context), stopped="")) == \
        {"run", "stage:1", "stage:2", "stage:3"}


def test_completed_phonon_result_carries_its_methods_section(tmp_path):
    """Results load unchanged; one extra read-only command reads the evidence and the Methods text is added."""

    import subprocess
    import sys

    import test_results as result_cases

    from backend.remote import RemoteCommandResult
    from backend.results import clear_results_cache, load_results_for_ended_job

    context = write_si_phonon_run(tmp_path)
    run_dir = context["run_dir"]
    workflow = {"stages": [
        {"stage_type": "relax", "theory": "pbe", "modifiers": [], "label": None, "options": {}},
        {"stage_type": "relax", "theory": "pbe", "modifiers": [], "label": None, "options": {}},
        {"stage_type": "phonon_forces", "theory": "pbe", "modifiers": [], "label": None, "options": {}},
    ], "label": None, "recipe": "phonons"}
    spec = {
        **result_cases.submission_spec,
        "flow_spec": {"workflow_spec": workflow, "workflow": "custom_workflow", "potcar_functional": "PBE_64"},
        "paths": {"run_dir": run_dir, "result_dir": f"{run_dir}/stage_03",
                  "stage_dirs": {f"stage_0{i}": f"{run_dir}/stage_0{i}" for i in (1, 2, 3)}},
    }
    sources = []

    class Runner(result_cases.RemoteParserRunner):
        def is_file(self, remote_path):
            return Path(remote_path).is_file() or super().is_file(remote_path)

        def run_python(self, source, **kwargs):
            sources.append(source)
            if "collect_methods_evidence" not in source:
                return super().run_python(source, **kwargs)
            assert "parse_result_paths" not in source
            run = subprocess.run([sys.executable, "-I", "-c", source], capture_output=True, text=True, timeout=60)
            return RemoteCommandResult(command="evidence", returncode=run.returncode, stdout=run.stdout,
                                       stderr=run.stderr, elapsed_s=0.1)

    clear_results_cache()
    clear_methods_cache()
    plain = load_results_for_ended_job(result_cases.monitoring_success, submission_spec=spec,
                                           runner_factory=lambda: Runner(), cache=False)
    assert "methods" not in plain and len(sources) == 1
    result = with_methods(plain, result_cases.monitoring_success, spec, runner_factory=lambda: Runner())
    assert len(sources) == 2
    assert {k: v for k, v in result.items() if k != "methods"} == plain
    assert result["methods"]["paragraphs"][2].startswith(
        "Harmonic phonons were calculated by the finite-displacement method with Phonopy 4.8.1 [")
    # A second view uses the cached Methods section: no further remote command.
    again = with_methods(plain, result_cases.monitoring_success, spec, runner_factory=lambda: Runner())
    assert again["methods"] == result["methods"] and len(sources) == 2


def _render(summary_extra):
    import main
    from starlette.requests import Request

    summary = {
        "status": "success", "title": "Results Summary", "final_energy_ev": -10.0, "energy_per_atom_ev": -5.0,
        "ionic_steps": 3, "electronic_convergence": True, "ionic_convergence": True, "final_formula": "Si", "natoms": 2,
        "files": {}, "diagnostics": {}, "visualizations": [], "viewer": {"format": "cif", "source": "CONTCAR", "cif": ""},
        **summary_extra,
    }
    request = Request({"type": "http", "method": "POST", "path": "/resume", "headers": []})
    page = main.templates.get_template("index.html")
    return page.render(request=request, **main.page_context(results_summary=summary, show_submitted_workflow=True))


def test_results_page_shows_the_methods_card_with_copy_and_bibtex(tmp_path):
    import html as html_lib
    import urllib.parse

    methods, _ = si_phonon_methods(tmp_path)
    without = _render({})
    page = _render({"methods": methods})
    assert "data-methods-section" not in without
    assert page.count("data-methods-section") == 1
    assert page.index("data-methods-section") < page.index("<summary>Results Diagnostics</summary>")
    section = page[page.index("data-methods-section"):page.index("<summary>Results Diagnostics</summary>")]
    assert "data-copy-input" in section
    copied = re.search(r'<pre class="input-preview" hidden>(.*?)</pre>', section, flags=re.S).group(1)
    assert html_lib.unescape(copied) == methods["text"]
    href = re.search(r'download="methods_references.bib"\s+href="data:application/x-bibtex;charset=utf-8,([^"]*)"', section).group(1)
    assert urllib.parse.unquote(html_lib.unescape(href)) == methods["bibtex"]
    assert "P. E. Blöchl, Projector augmented-wave method" in section
    assert "Check before use" not in section  # the Si text has nothing to flag
    # The rest of the results page is unchanged by the card.
    assert without == _render({"methods": {"status": "unavailable"}})
    assert page.replace(section, "") .count("Results Diagnostics") == without.count("Results Diagnostics")


def test_the_methods_package_stays_outside_the_runtime_package():
    from backend.runtime_package import build_runtime_package_manifest, runtime_package_manifest_digest

    manifest = build_runtime_package_manifest()
    assert not any("methods" in path for path in manifest)
    # The runtime package after the PBEsol base (r2SCAN spec section 13, v3.0.0: PBEsol for the retired PBE, automatic D3 and +U placement and the dimensionality refusal removed, no WAVECAR into spin-orbit jobs; 88 files); 5e64f4e7… after the V0 tools (r2SCAN spec PR 8: per-site starting moments in ``parser``, the new ``calculations/validation_plans.py`` and ``calculations/validation_input_sets.py`` and their hooks in ``r2scan_standard`` and ``registry``; 88 files); eaa99852… after r2SCAN spec PR 7 (HSE06 and phonons on the MP24 POTCARs, the ``_h`` lanthanide phonon refusal; adds ``calculations/potcar_symbol_set.py``, 86 files); a8b93534… after the stage record gained its symmetry tags and starting POSCAR (stage-execution schema 3, bmd-lean KPOINT_SYMMETRY_SPEC Q6, 30 Dec 2026; ``remote_result_parser``); 9691d3b3… after the review of every result-criteria scan hit (comment lines only); d22124e2… after the run_python_sections docstring note (``remote``); 10ce1842… after the D-035 result-criteria markers (comment lines only, no behaviour change); 0b9d95f1… after the contained read streamed its file under a silence limit (R21, 28 Dec 2026; ``secure_remote_read``, ``paramiko_remote``); 11c269ef… after the success-only results gate removed (R1, 28 Dec 2026; ``results``); 07b632be… after results of ended jobs were read stage by stage by VASP's own verdict, in sections (item 1, 28 Dec 2026; ``remote_result_parser``); 92ea28c9… after non-finite phonon values dropped point by point (audit item 14, 28 Dec 2026; ``remote_result_parser``); 79b8ea7f… after no caps on USPEX tables or Custodian corrections (audit items 16 and 21, 28 Dec 2026; ``structure_search.results``, ``remote_result_parser``); ae89a222… after finalist selection policy 2 (28 Dec 2026, no BMD grouping); 5b3b2c4b… after
    # "BMD returns results; only VASP decides" (28 Dec 2026); 214900dd… after
    # the geometry-convergence removal and the common VASP settings (v2.0.0);
    # e00422b4… after USPEX PR D (the MP24 search ladder) and its review; fa04caa3… before the review,
    # 47880f82… before PR D (r2SCAN spec PR 5,
    # the phase diagram on the r2SCAN standard), 4b418dc0… (PR 4, the r2SCAN switch; 3a37c255… before its
    # review's import merge), and 6da5817b…
    # was main's before the switch; v1.11.0 (feb3628) reproduces 594603c9… (history in
    # test_machine_api_structure_search_monitoring.test_the_runtime_package_is_the_reviewed_one).
    assert runtime_package_manifest_digest(manifest) == (
        "75d1c4f79d241bcdccbe77e5e26921ab485043477397455890cdb8a6b6717b18")
    for path in (ROOT / "backend").rglob("*.py"):
        assert "publication_methods" not in path.read_text(encoding="utf-8"), path


def test_validation_tool_renders_the_page_checks(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("methods_validation", ROOT / "tools" / "methods_validation.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    methods, _ = si_phonon_methods(tmp_path)
    summary = {
        "status": "success", "title": "Results Summary", "final_energy_ev": -10.0, "energy_per_atom_ev": -5.0,
        "ionic_steps": 3, "electronic_convergence": True, "ionic_convergence": True, "final_formula": "Si", "natoms": 2,
        "files": {}, "diagnostics": {}, "visualizations": [], "viewer": {"format": "cif", "source": "CONTCAR", "cif": ""},
        "methods": methods,
    }
    checks = tool.render_page(summary)
    assert checks["methods_card"] == 1 and checks["results_diagnostics"] is True
    source = (ROOT / "tools" / "methods_validation.py").read_text(encoding="utf-8")
    for forbidden in ("put_text", "put_bytes", "upload_file", "remove(", "rename(", "sbatch", "scancel", "start_background"):
        assert forbidden not in source


def test_a_single_relaxation_reads_correctly_and_states_criteria_not_attainment(tmp_path):
    (tmp_path / "s1").mkdir()
    (tmp_path / "s1" / "vasprun.xml").write_text(vasprun_header_xml(PASS_2), encoding="utf-8")
    evidence = ev.collect_methods_evidence({"run_dir": str(tmp_path), "stages": [
        {"index": 1, "stage_type": "relax", "theory": "pbe", "modifiers": [], "dir": str(tmp_path / "s1")}]})
    unknown = build_methods(evidence, result={"status": "success"})
    geometry = unknown["paragraphs"][1]
    assert geometry.startswith("The ionic positions, cell shape and cell volume were optimised with the conjugate-gradient")
    assert "The the" not in unknown["text"]
    assert geometry.endswith("with convergence criteria of 10⁻⁷ eV for the electronic self-consistency and 0.001 eV Å⁻¹ "
                             "for the residual forces.")
    not_converged = build_methods(evidence, result={"status": "success", "geometry_relaxation": {
        "vasp_reported": {"converged_ionic": False, "converged_electronic": True}, "ionic_steps": 99}})
    assert "ionic relaxation ended" not in not_converged["text"]
    assert any("does not show convergence" in n for n in not_converged["notes"])


def test_displacement_claims_need_matching_force_calculations(tmp_path):
    context = write_si_phonon_run(tmp_path)
    evidence = ev.collect_methods_evidence(context)
    evidence["stages"][2]["force_calculations"] = 2
    methods = build_methods(evidence, result={"status": "success"})
    assert "Phonopy generated a single displacement." in methods["paragraphs"][2]
    assert "built from Phonopy's unit cell" in methods["paragraphs"][2]  # no relaxed cell to match it to
    assert any("could not be matched to the final relaxed cell" in n for n in methods["notes"])
    assert "one force calculation was performed" not in methods["text"]
    assert any("lists 1 displacements, but 2 force calculations" in n for n in methods["notes"])


def test_a_diagonal_supercell_reads_as_a_multiple_of_the_cell():
    from publication_methods.render import _supercell_phrase

    lattice = {"a": 8.0, "b": 8.0, "c": 12.5, "alpha": 90.0, "beta": 90.0, "gamma": 120.0}
    assert _supercell_phrase([[2, 0, 0], [0, 2, 0], [0, 0, 1]], 48, lattice) == (
        "a 48-atom 2 × 2 × 1 supercell of the relaxed cell (a = 8 Å, b = 8 Å, c = 12.5 Å; α = 90°, β = 90°, γ = 120°)")


def test_without_the_relaxation_diagnostic_the_reported_relaxation_is_used(tmp_path):
    context = write_si_phonon_run(tmp_path)
    evidence = ev.collect_methods_evidence(context)
    cif = ("data_Si\n_cell_length_a   3.83959000\n_cell_length_b   3.83959000\n_cell_length_c   3.83959000\n"
           "_cell_angle_alpha   60.00000000\n_cell_angle_beta   60.00000000\n_cell_angle_gamma   60.00000000\n")
    result = {"status": "success", "ionic_convergence": True, "electronic_convergence": True, "ionic_steps": 2,
              "viewer": {"format": "cif", "cif": cif}}
    methods = build_methods(evidence, result=result)
    assert "the ionic relaxation ended after 2 steps, before the limit of 99 steps set by NSW." in methods["text"]
    assert "built from the relaxed cell with the supercell matrix" in methods["text"]
    # A workflow whose reported output is not the relaxation makes no convergence claim from it.
    static = {"ionic_convergence": True, "electronic_convergence": True}
    from publication_methods.render import final_relaxation_record
    assert final_relaxation_record(static, ["relax", "static"]) is None


def _dft_u_static_methods(tmp_path, u_values, potcars):
    static = {"ENCUT": 620.0, "EDIFF": 1e-06, "ISMEAR": -5, "SIGMA": 0.05, "NSW": 0, "ISPIN": 2,
              "LDAU": True, "LDAUTYPE": 2, "LDAUL": [2, -1], "LDAUU": u_values, "LDAUJ": [0.0, 0.0]}
    (tmp_path / "s1").mkdir()
    (tmp_path / "s1" / "vasprun.xml").write_text(vasprun_header_xml(static, potcars=potcars), encoding="utf-8")
    evidence = ev.collect_methods_evidence({"run_dir": str(tmp_path), "stages": [
        {"index": 1, "stage_type": "static", "theory": "pbe", "modifiers": ["dft_u"], "dir": str(tmp_path / "s1")}]})
    return build_methods(evidence, result={"status": "success"})["paragraphs"][0]


def test_mp_u_values_are_named_with_the_datasets_they_were_fitted_with(tmp_path):
    general = _dft_u_static_methods(tmp_path, [5.3, 0.0], ((1, "Fe", "PAW_PBE Fe 06Sep2000"),
                                                          (1, "O", "PAW_PBE O 08Apr2002")))
    assert ("U_eff = 5.3 eV on Fe d; the U values are the Materials Project GGA+U values (pymatgen-core "
            "MPRelaxSet.yaml), which the Materials Project fitted with its own PAW datasets (Fe_pv), "
            "not with the Fe dataset used here)") in general


def test_mp_u_values_with_mp_datasets_claim_no_difference(tmp_path):
    general = _dft_u_static_methods(tmp_path, [3.32, 0.0], ((1, "Co", "PAW_PBE Co 06Sep2000"),
                                                           (1, "O", "PAW_PBE O 08Apr2002")))
    assert "fitted with its own PAW datasets (Co))" in general and "used here" not in general


# --- r2SCAN-only rules (docs/r2scan-standard-spec.md sections 4.2 and 6) ------------------------------------

def _r2scan_static_methods(tmp_path, extra, submission_spec=None):
    static = {"ENCUT": 680.0, "EDIFF": 1e-06, "ISMEAR": -5, "SIGMA": 0.05, "NSW": 0, "ISPIN": 2,
              "METAGGA": "R2scan", **extra}
    (tmp_path / "s1").mkdir()
    (tmp_path / "s1" / "vasprun.xml").write_text(vasprun_header_xml(static), encoding="utf-8")
    evidence = ev.collect_methods_evidence({"run_dir": str(tmp_path), "stages": [
        {"index": 1, "stage_type": "static", "theory": "r2scan", "modifiers": [], "dir": str(tmp_path / "s1")}]})
    return build_methods(evidence, result={"status": "success"}, submission_spec=submission_spec)


def test_the_r2scan_d3_rule_and_its_reference_are_gone():
    # r2SCAN spec section 4.2 (amended 27 Dec 2026), PR 7: one flat method with no
    # dispersion, so d3_bj_r2scan is retired and ehlert2021_r2scan_d4 removed (PR 2,
    # #116, added both; v1.11.0 has neither).
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    assert "d3_bj_r2scan" not in registry["methods"]
    assert "ehlert2021_r2scan_d4" not in registry["references"]


STANDARD_3 = {"bmd_standard": {"id": "bmd_compute.bmd_standard", "version": 3},
              "runtime_parity": {"packages": {"atomate2": "0.1.5", "pymatgen-core": "2026.7.16"}}}


@pytest.mark.parametrize("version, expected", [(3, True), (2, False), (None, False)])
def test_the_mp_r2scan_input_set_is_named_only_under_standard_3(tmp_path, version, expected):
    spec = {"bmd_standard": {"id": "bmd_compute.bmd_standard", "version": version}} if version else None
    methods = _r2scan_static_methods(tmp_path, {}, submission_spec=spec)
    # r2SCAN spec section 2.5 (a), amended 27 Dec 2026 (PR 7; PRs 4-6 rendered the
    # first wording, "... applied consistently, with BMD's stricter convergence settings").
    named = ("with the Materials Project r²SCAN workflow (atomate2" in methods["paragraphs"][0]
             and "MP24DoubleRelaxStaticMaker" in methods["paragraphs"][0]
             and "unmodified, applied consistently to every calculation." in methods["paragraphs"][0])
    assert named is expected
    assert "stricter" not in " ".join(methods["paragraphs"])
    assert "kingsbury2022_r2scan_workflow" not in {r["key"] for r in methods["references"]}
    assert any("(Kingsbury, Gupta" in n and "pending" in n for n in methods["notes"]) is expected
    # The two limitations of section 4.4, stated under standard 3 only, their references pending.
    limitations = [p for p in methods["paragraphs"] if p.startswith("Two limitations of r²SCAN")]
    assert bool(limitations) is expected
    if expected:
        assert "self-interaction error" in limitations[0] and "underbound" in limitations[0]
        keys = {r["key"] for r in methods["references"]}
        assert not keys & {"saigautam2018_scan_tmo", "swathilakshmi2023_r2scan_tmo", "kothakonda2023_r2scan_stability"}
        assert sum("is pending verification" in n and "localised d and f" in n for n in methods["notes"]) == 3


def test_the_r2scan_workflow_sentence_names_the_recorded_versions(tmp_path):
    methods = _r2scan_static_methods(tmp_path, {}, submission_spec=STANDARD_3)
    general = methods["paragraphs"][0]
    assert ("The calculations used r²SCAN with the Materials Project r²SCAN workflow (atomate2 0.1.5 "
            "MP24DoubleRelaxStaticMaker, pymatgen-core 2026.7.16 MP24RelaxSet/MP24StaticSet), unmodified, "
            "applied consistently to every calculation.") in general


def test_hse06_on_the_r2scan_geometry_names_the_standard_and_the_shared_paw_datasets(tmp_path):
    relax = {"ENCUT": 680.0, "EDIFF": 1e-05, "EDIFFG": -0.02, "ISMEAR": 0, "SIGMA": 0.05, "NSW": 99,
             "IBRION": 2, "ISIF": 3, "ISPIN": 2, "METAGGA": "R2scan"}
    hse = {"ENCUT": 680.0, "EDIFF": 1e-06, "ISMEAR": 0, "SIGMA": 0.05, "NSW": 0, "ISPIN": 2,
           "LHFCALC": True, "HFSCREEN": 0.2, "AEXX": 0.25}
    stages = []
    for index, (stage_type, theory, incar) in enumerate(
            [("relax", "r2scan", relax), ("static", "hse06", hse)], start=1):
        (tmp_path / f"s{index}").mkdir()
        (tmp_path / f"s{index}" / "vasprun.xml").write_text(vasprun_header_xml(incar), encoding="utf-8")
        stages.append({"index": index, "stage_type": stage_type, "theory": theory, "modifiers": [],
                       "dir": str(tmp_path / f"s{index}")})
    evidence = ev.collect_methods_evidence({"run_dir": str(tmp_path), "stages": stages})
    methods = build_methods(evidence, result={"status": "success"}, submission_spec=STANDARD_3)
    general = methods["paragraphs"][0]
    # PR 7: HSE06 on the r2SCAN standard's geometry, one POTCAR per element across
    # the calculation (v1.11.0: HSE06 on a PBE geometry, atomate2's POTCARs).
    assert "The geometry was optimised with the Materials Project r²SCAN workflow (atomate2 0.1.5" in general
    assert "the HSE06 static calculations were performed on that geometry with the same PAW datasets" in general
    assert "applied consistently to every calculation." not in general


PBESOL_RELAX = {"ENCUT": 680.0, "EDIFF": 1e-05, "EDIFFG": -0.02, "ISMEAR": 0, "SIGMA": 0.05, "NSW": 99,
                "IBRION": 2, "ISIF": 3, "ISPIN": 2, "GGA": "Ps"}
R2SCAN_RELAX = {"ENCUT": 680.0, "EDIFF": 1e-05, "EDIFFG": -0.02, "ISMEAR": 0, "SIGMA": 0.05, "NSW": 99,
                "IBRION": 2, "ISIF": 3, "ISPIN": 2, "METAGGA": "R2scan"}


def _methods_of(tmp_path, stages, submission_spec=STANDARD_3):
    recorded = []
    for index, (stage_type, theory, incar) in enumerate(stages, start=1):
        (tmp_path / f"s{index}").mkdir()
        (tmp_path / f"s{index}" / "vasprun.xml").write_text(vasprun_header_xml(incar), encoding="utf-8")
        recorded.append({"index": index, "stage_type": stage_type, "theory": theory, "modifiers": [],
                         "dir": str(tmp_path / f"s{index}")})
    evidence = ev.collect_methods_evidence({"run_dir": str(tmp_path), "stages": recorded})
    return build_methods(evidence, result={"status": "success"}, submission_spec=submission_spec)


def test_pbesol_is_named_and_cited(tmp_path):
    methods = _methods_of(tmp_path, [("relax", "pbesol", PBESOL_RELAX)])
    # PRs 4-6 could not identify GGA = PS; PR 7 to v2.0.0 named it with its reference pending.
    assert "the PBEsol generalised-gradient approximation [" in methods["paragraphs"][0]
    assert not any("could not be identified" in n for n in methods["notes"])
    assert not any("PBEsol (Perdew, Ruzsinszky" in n for n in methods["notes"])
    assert "perdew2008_pbesol" in {r["key"] for r in methods["references"]}


def test_the_standards_pbesol_pre_relaxation_is_part_of_the_standard(tmp_path):
    static = {"ENCUT": 680.0, "EDIFF": 1e-06, "ISMEAR": -5, "SIGMA": 0.05, "NSW": 0, "ISPIN": 2, "METAGGA": "R2scan"}
    methods = _methods_of(tmp_path, [("relax", "pbesol", PBESOL_RELAX), ("relax", "r2scan", R2SCAN_RELAX),
                                     ("static", "r2scan", static)])
    assert "unmodified, applied consistently to every calculation." in methods["paragraphs"][0]


def test_a_pbesol_stage_outside_the_pre_relaxation_is_named_as_performed_on_the_standards_geometry(tmp_path):
    # Spec section 13.6: PBEsol counts as the standard only as its pre-relaxation
    # (v2.0.0 counted every PBEsol stage as the standard's).
    static = {"ENCUT": 680.0, "EDIFF": 1e-06, "ISMEAR": 0, "SIGMA": 0.05, "NSW": 0, "ISPIN": 2, "GGA": "Ps"}
    methods = _methods_of(tmp_path, [("relax", "pbesol", PBESOL_RELAX), ("relax", "r2scan", R2SCAN_RELAX),
                                     ("static", "pbesol", static)])
    general = methods["paragraphs"][0]
    assert "applied consistently to every calculation." not in general
    assert "the PBEsol static calculations were performed on that geometry with the same PAW datasets" in general


def test_a_pbe_run_under_standard_3_does_not_claim_the_r2scan_input_set(tmp_path):
    (tmp_path / "s1").mkdir()
    (tmp_path / "s1" / "vasprun.xml").write_text(vasprun_header_xml(STATIC), encoding="utf-8")
    evidence = ev.collect_methods_evidence({"run_dir": str(tmp_path), "stages": [
        {"index": 1, "stage_type": "static", "theory": "pbe", "modifiers": [], "dir": str(tmp_path / "s1")}]})
    methods = build_methods(evidence, result={"status": "success"}, submission_spec={"bmd_standard": {"version": 3}})
    assert "r²SCAN input set" not in methods["paragraphs"][0]


def test_a_v111_geometry_the_check_did_not_accept_is_described_by_its_probe_values():
    # v2.0.0 removed the adaptive geometry convergence; a v1.11.0 run whose
    # geometry it did not accept is described by its recorded probe values,
    # with no "did not accept" note and no acceptance limits.
    from publication_methods.render import convergence_sentence

    record = {**SI_CONVERGENCE, "status": "unresolved", "accepted_stage": None,
              "attempts": [{**SI_CONVERGENCE["attempts"][0], "probe_pressure_kbar": 4.0, "decision": "stop"}]}
    notes = []
    sentence = convergence_sentence(record, notes)
    assert notes == []
    assert "plane-wave cutoff of 700 eV" in sentence and "hydrostatic pressure of 4.00 kbar" in sentence
    assert "limit" not in sentence and "accept" not in sentence
    accepted = convergence_sentence(SI_CONVERGENCE, [])
    assert "acceptance limits" in accepted


def test_kpoints_labels_are_read_whole_and_never_truncated(tmp_path):
    """R22, R24, R25 (28 Dec 2026): KPOINTS read whole, every label, no label shortened (up to
    v1.11.0, feb3628: refused above 4 MiB, the first 200 labels, 200 characters)."""

    long_label = "L" * 250
    rows = [f"0.0 0.0 {i % 1000 / 1000:.3f} 0 P{i % 250:03d}" for i in range(200_000)]
    text = "\n".join(["labelled path", str(len(rows) + 1), "Reciprocal", *rows, f"0.5 0.5 0.5 0 {long_label}"]) + "\n"
    assert len(text.encode()) > 4 * 1024 * 1024
    (tmp_path / "KPOINTS").write_text(text, encoding="utf-8")
    evidence = ev.methods_kpoints_labels(str(tmp_path))
    assert evidence["available"] is True and evidence["style"] == "explicit"
    assert len(evidence["labels"]) == 251 and long_label in evidence["labels"]
