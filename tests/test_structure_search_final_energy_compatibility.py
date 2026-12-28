"""A structure's origin does not change the methodology of its final energy.

Path A: a known structure submitted to BMD Compute for its final static energy, the phase-diagram
static (``phase_diagram_static``/2: MP24's r2SCAN static, no DFT-D3, no +U; here as a CIF, as from a
database). For these 3D structures it plans the same calculation as the ordinary Static Energy
(``energy_only``).
Path B: the same structure found by a USPEX search, read from the search's results, and given its
final energy through ``finalists.final_evaluation_request``.

Both are planned by ``main.plan_calculation_request``; the test compares what each would run on
POWER: the resolved workflow and automatic treatments, every stage's INCAR and KPOINTS, the VASP
executables, the POTCARs and cutoffs, and the flow specification, not reported energies. The
search's own fitness step is checked to use the same Hamiltonian as Path A's static stage.
"""

from __future__ import annotations

import pytest

import main
from backend.structure_search import finalists, incar_policy
from backend.structure_search.search_plan import build_search_plan_from_formula, render_prepared_files

GENERATOR = {"commit": "test", "dirty": False}


def _prototype(name):
    from pymatgen.core import Lattice, Structure

    if name == "Au":
        return Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.08), ["Au"], [[0, 0, 0]])
    if name == "NiO":
        return Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.18), ["Ni", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    raise KeyError(name)


def _uspex_results(tmp_path, plan, structure, individual: int, energy: float):
    """A results1/ folder as USPEX 25.0 writes it (Parameters.txt and a gatheredPOSCARS block)."""

    files = render_prepared_files(plan, bridge_path="/bmd/placeholder/bmd_bridge.sh", generator=GENERATOR)
    results = tmp_path / "search" / "results1"
    results.mkdir(parents=True)
    (results / "Parameters.txt").write_bytes(files["INPUT.txt"])
    lattice = "\n".join("  ".join(f"{x:20.10f}" for x in row) for row in structure.lattice.matrix)
    elements = list(dict.fromkeys(site.specie.symbol for site in structure))
    counts = [sum(site.specie.symbol == el for site in structure) for el in elements]
    ordered = [site for el in elements for site in structure if site.specie.symbol == el]
    coords = "\n".join("  ".join(f"{x:20.10f}" for x in site.frac_coords) for site in ordered)
    (results / "gatheredPOSCARS").write_text(
        f"number={individual}, energy={energy}, e_above_hull=0.0, opt_property=0.0\n1.0\n{lattice}\n"
        f"{' '.join(elements)}\n{' '.join(map(str, counts))}\nDirect\n{coords}\n"
    )
    return tmp_path / "search"


def _executables(plan):
    """Each stage's VASP executable (a one-stage preview names a single ``vasp_executable``)."""

    inputs = plan.generated_inputs
    if "vasp_executables" in inputs:
        return [row["executable"] for row in inputs["vasp_executables"]]
    return [inputs["vasp_executable"]]


def _comparable(plan):
    flow = dict(plan.submission_spec["flow_spec"])
    structure = flow.pop("structure")
    return {
        "workflow_spec": plan.workflow_spec,
        "applied_treatments": [t.consideration_id for t in plan.default_treatment_resolution.applied_treatments],
        "incar": plan.generated_inputs["incar"],
        "kpoints": plan.generated_inputs["kpoints"],
        "vasp_executables": _executables(plan),
        "potcar": plan.submission_spec["potcar"],
        "flow_spec": flow,
    }, structure


@pytest.mark.parametrize(("formula", "treatments"), [
    # From method considerations policy v8 every ordinary calculation, and so every finalist, is spin-polarised.
    ("Au", ["spin.always_on", "soc.heavy_elements"]),
    # r2SCAN spec PR 5: the r2SCAN final static carries no +U (v1.11.0 and PR 4: PBE+U, so
    # "dftu.mp_oxide_fluoride" too).
    ("NiO", ["spin.always_on"]),
])
def test_known_and_discovered_structures_get_the_same_final_methodology(tmp_path, formula, treatments):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.cif import CifWriter

    structure = _prototype(formula)

    # Path A: a known structure, submitted as a CIF.
    path_a = main.plan_calculation_request(
        structure_text=str(CifWriter(structure)), fmt="cif", desired_output="phase_diagram_static",
        timestamp="20261210-000000", submission_attempt_id="00000000-0000-4000-8000-00000000000a")

    # Path B: the same structure found by a USPEX search of the formula.
    search = build_search_plan_from_formula(formula, generator=GENERATOR)
    calculation_dir = _uspex_results(tmp_path, search, structure, individual=7, energy=-12.345)
    [finalist] = finalists.final_evaluation_requests(str(calculation_dir), search.digest, [7], energies={7: -12.345})
    assert finalist["request"]["desired_output"] == "phase_diagram_static"
    assert finalist["origin"]["search_plan_digest"] == search.digest
    assert finalist["origin"]["individual_id"] == 7
    assert finalist["origin"]["search_energy_grade"].startswith("search-grade")
    path_b = main.plan_calculation_request(
        **finalist["request"], timestamp="20261210-000000", submission_attempt_id="00000000-0000-4000-8000-00000000000b")

    a, structure_a = _comparable(path_a)
    b, structure_b = _comparable(path_b)
    assert a["applied_treatments"] == b["applied_treatments"] and sorted(a["applied_treatments"]) == sorted(treatments)
    for key in a:
        assert a[key] == b[key], key
    # The structures are the same crystal (only their text differs: CIF versus USPEX POSCAR).
    assert StructureMatcher(primitive_cell=False, scale=False).fit(path_a.structure, path_b.structure)
    assert structure_a.keys() == structure_b.keys()

    # The search's ranking step is MP24's r2SCAN static, the job of Path A's final static
    # (INCAR policy 6, USPEX PR D): every setting of the ranking step equals the final static's,
    # except the search-wide tags (NCORE, KPAR, LWAVE, LCHARG), MAGMOM/KSPACING (written per
    # candidate) and SOC, which finalists only get (lab decision of 16 Dec 2026), so for Au
    # the final static runs vasp_ncl while the ranking step runs vasp_std. (v1.11.0, feb3628,
    # and r2SCAN spec PR 5 compared BMD's PBE ranking static and its treatment settings.)
    from backend.generated_inputs import generated_input_stage_previews

    previews = generated_input_stage_previews(path_a.structure, path_a.workflow_spec, potcar_functional="PBE_64")
    static = {k: incar_policy._plain(v) for k, v in dict(previews[-1]["input_set"].incar).items()}
    ranking = search.record["screening_and_ranking"]["steps"][4]["incar"]
    search_only = {"NCORE", "KPAR", "LWAVE", "LCHARG"}
    soc = {"LSORBIT", "LNONCOLLINEAR", "SAXIS", "ISPIN"} if static.get("LSORBIT") else set()
    for key, value in ranking.items():
        if key not in search_only | soc:
            assert static[key] == value, key
    assert not {"LSORBIT", "LNONCOLLINEAR", "SAXIS", "IVDW"} & set(ranking)
    assert not any(key.startswith("LDAU") for key in set(static) | set(ranking))
    assert search.record["screening_and_ranking"]["per_candidate"]["corrections"]["steps"] == [3, 4, 5]
    final = "vasp_ncl" if static.get("LSORBIT") else "vasp_std"
    assert final == _executables(path_a)[-1]
    assert final == ("vasp_ncl" if "soc.heavy_elements" in treatments else "vasp_std")


def test_a_search_energy_is_never_the_final_energy():
    record = finalists.final_evaluation_record()
    assert record["desired_output"] == "phase_diagram_static"
    assert "never reported as final energies" in record["search_energies"]


# Moved from tests/test_structure_search_per_candidate_dispersion.py (removed with
# INCAR policy 6, USPEX PR D): the finalist record and the origin's reader of a
# policy-5 search's step-4 DFT-D3 decision stay. The record's text changed for
# policy 6 (v1.11.0, feb3628, described the policy-5 D3 rule as current).

def test_the_finalist_record_states_the_d3_rule_and_that_stripping_is_pending():
    record = finalists.final_evaluation_record()
    assert "no step carries DFT-D3" in record["geometry_dispersion"]
    assert "0D/2D" in record["geometry_dispersion"]   # policy 5 searches, still described
    assert "MP24's r2SCAN relaxation" in record["geometry"]
    assert record["final_static_dispersion"]["status"] == "applied"
    assert "phase_diagram_static" in record["final_static_dispersion"]["recipe"]


def test_the_origin_says_how_the_geometry_was_relaxed():
    from pymatgen.core import Lattice, Structure

    two_d = "dispersion.two_dimensional_connectivity"
    structure = Structure(Lattice.cubic(4.08), ["Au"] * 4, [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    with_d3 = finalists.final_evaluation_request(structure, plan_digest="sha256:" + "0" * 64, individual_id=3,
                                                 step4_dispersion={"applied": True, "trigger": two_d})
    without = finalists.final_evaluation_request(structure, plan_digest="sha256:" + "0" * 64, individual_id=3,
                                                 step4_dispersion={"applied": False, "trigger": "none"})
    unknown = finalists.final_evaluation_request(structure, plan_digest="sha256:" + "0" * 64, individual_id=3)
    assert with_d3["origin"]["geometry"] == "PBE-D3-relaxed (0D/2D)"
    assert without["origin"]["geometry"] == "PBE-relaxed"
    assert "step4_dispersion" not in unknown["origin"]
    assert with_d3["request"] == without["request"] == unknown["request"]
