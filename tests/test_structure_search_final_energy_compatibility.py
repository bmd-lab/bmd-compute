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

    # The search's fitness step carries the same treatment settings as Path A's static stage,
    # except SOC (INCAR policy v4): SOC is applied to finalists only, so for Au the final static
    # (Paths A and B) runs vasp_ncl while the search's ranking step runs vasp_std.
    # r2SCAN spec PR 5, until PR 6 moves the search ladder onto r2SCAN: the ranking step is still
    # BMD's PBE static, so it keeps PBE+U (the LDAU* keys and LMAXMIX 4) that the r2SCAN final
    # static never has (v1.11.0 and PR 4: every ranking setting equalled the final static's).
    from backend.generated_inputs import generated_input_stage_previews

    previews = generated_input_stage_previews(path_a.structure, path_a.workflow_spec, potcar_functional="PBE_64")
    static = {k: incar_policy._plain(v) for k, v in dict(previews[-1]["input_set"].incar).items()}
    ranking = next(row for row in search.record["screening_and_ranking"]["bmd_treatments"]["steps"] if row["step"] == 5)
    interim_pbe_plus_u = {key for key in ranking["treatment_settings"] if key.startswith("LDAU") or key == "LMAXMIX"}
    assert bool(interim_pbe_plus_u) is (formula == "NiO")
    assert not any(key.startswith("LDAU") for key in static)
    for key, value in ranking["treatment_settings"].items():
        if key not in interim_pbe_plus_u:
            assert static[key] == value, key
    assert not {"LSORBIT", "LNONCOLLINEAR", "SAXIS"} & set(ranking["treatment_settings"])
    assert ranking["executable"] == "vasp_std"
    final = "vasp_ncl" if static.get("LSORBIT") else "vasp_std"
    assert final == _executables(path_a)[-1]
    assert final == ("vasp_ncl" if "soc.heavy_elements" in treatments else "vasp_std")


def test_a_search_energy_is_never_the_final_energy():
    record = finalists.final_evaluation_record()
    assert record["desired_output"] == "phase_diagram_static"
    assert "never reported as final energies" in record["search_energies"]
