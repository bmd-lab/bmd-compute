"""Structure searches carry BMD's automatic treatments of their composition.

BMD's composition-level resolver (default_treatments.resolve_composition_treatments)
decides spin polarisation from the element screen, DFT+U and SOC for a
composition (docs/methodology.md section 2). From method considerations policy
v8 an ordinary calculation is also always spin-polarised; searches keep the
element screen (lab decision, Dec 2026), so the reference here is an ordinary
calculation's INCARs under the composition-level treatments.
A search uses the same decision, taken from the resolver and BMD's
generators: relaxation steps 1-4 carry what BMD sets in Geometry
Optimisation, the ranking step 5 what it sets in the Static Energy except
SOC, which finalists receive (INCAR policy v4, lab decision 16 Dec 2026).
The candidate-dependent part (MAGMOM per atom) comes from the launch bridge.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from conftest import synthetic_enmax_metadata, use_enmax_metadata

from backend.structure_search import incar_policy
from backend.structure_search.bridge.launcher import (
    NONCOLLINEAR_EXECUTABLE,
    CandidateIncarError,
    LauncherSettings,
    complete_candidate_incar,
    magmom_line,
    poscar_atom_count,
    run_search,
    treatment_launch_settings,
)
from backend.structure_search.search_plan import (
    build_search_plan_from_formula,
    prepare_search_directory,
    render_prepared_files,
    verify_prepared_directory,
)

FIXTURES = Path(__file__).parent / "fixtures" / "structure_search"
BRIDGE_FIXTURES = Path(__file__).parent / "fixtures" / "structure_search_bridge"
# SYNTHETIC ENMAX values (PBE_64 published values where known).
SEARCH_ENMAX = {"Si": 245.345, "Au": 229.943, "Al": 240.3, "Li_sv": 499.034, "O": 400.0, "Fe_pv": 293.238,
                "Ni_pv": 367.893, "Ir": 210.864, "Mn_pv": 269.865, "W_sv": 223.141}
GENERATOR = {"commit": "test", "dirty": False}
SOC_TAGS = {"LSORBIT": True, "LNONCOLLINEAR": True, "ISYM": 0, "SAXIS": [0, 0, 1], "GGA_COMPAT": False}


@pytest.fixture(autouse=True)
def search_enmax_metadata(monkeypatch, tmp_path):
    use_enmax_metadata(monkeypatch, tmp_path / "enmax.json", synthetic_enmax_metadata(SEARCH_ENMAX))


def _ladder(elements, counts=None):
    return incar_policy.incar_ladder(incar_policy.search_cutoff_record(elements), counts=counts)


def _ordinary_stage_incars(structure, *, without_soc=False):
    """INCARs of ordinary BMD PBE calculations of ``structure`` under the composition-level
    treatments a search carries (pass 1, static), MAGMOM kept.

    BMD standard 3: Relaxed Energy and the phase-diagram static are now r2SCAN, while the
    search still mirrors BMD's PBE stages (two-pass PBE relaxation, PBE static) until spec
    PR 6. Pass 1 is therefore the first PBE relaxation of the Electronic DOS, and the static
    (and the applied treatments, SOC included) an ordinary BMD PBE Static Energy stage, the
    stage the search's own ladder builds (``incar_policy._bmd_stage_incars``)
    (v1.11.0: pass 1 and static of Relaxed Energy; PR B: the then-PBE phase-diagram static).

    ``without_soc``: the same calculation with every treatment BMD applies except SOC
    (what the ranking step carries); the applied treatments are still those BMD decides.
    """
    from dataclasses import replace

    from backend.calculations.models import Modifier

    from backend.calculations.default_treatments import resolve_composition_treatments
    from backend.calculations.geometry_relaxation import freeze_plane_wave_cutoffs
    from backend.calculations.models import StageSpec, StageType, Theory, WorkflowSpec
    from backend.calculations.registry import desired_output_workflow_spec
    from backend.generated_inputs import generated_input_stage_previews

    def stage_incar(base, index):
        resolved = resolve_composition_treatments(structure, base)
        workflow = resolved.resolved_workflow
        if without_soc:
            workflow = replace(workflow, stages=tuple(
                replace(stage, modifiers=frozenset(m for m in stage.modifiers if m is not Modifier.SOC))
                for stage in workflow.stages
            ))
        workflow = freeze_plane_wave_cutoffs(structure, workflow, potcar_functional="PBE_64")
        previews = generated_input_stage_previews(structure, workflow, potcar_functional="PBE_64")
        incar = {k: incar_policy._plain(v) for k, v in dict(previews[index]["input_set"].incar).items()}
        return incar, resolved

    pass_1, _ = stage_incar(desired_output_workflow_spec("electronic_dos"), 0)
    static, resolved = stage_incar(WorkflowSpec(stages=(StageSpec(stage_type=StageType.STATIC, theory=Theory.PBE),)), 0)
    return pass_1, static, [t.consideration_id for t in resolved.applied_treatments]


def _expected_ladder_steps(pass_1, static, elements):
    """Steps 4 and 5 built by hand from an ordinary calculation's INCARs, as the ladder rule states."""

    step_4 = {k: v for k, v in pass_1.items() if k != "MAGMOM"}
    step_5 = {k: v for k, v in static.items() if k not in incar_policy.OUTPUT_ONLY_STATIC_KEYS and k != "MAGMOM"}
    step_5.update(incar_policy.RANKING_IONIC)
    step_5["ENCUT"] = incar_policy.ladder_cutoffs(incar_policy.search_cutoff_record(elements))["ranking"]
    out = []
    for number, settings in ((4, step_4), (5, step_5)):
        wide = incar_policy.search_wide_settings(number)
        if settings.get("LSORBIT"):
            wide.pop("ISPIN")
        elif "ISPIN" in settings:
            wide["ISPIN"] = settings["ISPIN"]
        settings = {k: v for k, v in settings.items() if k not in wide}
        settings.update(wide)
        out.append(settings)
    return out


def _prototype(name):
    """Ordinary 3D crystal structures (textbook prototypes) of the test compositions."""

    from pymatgen.core import Lattice, Structure

    cubic = Lattice.cubic
    if name == "Au":  # fcc
        return Structure.from_spacegroup("Fm-3m", cubic(4.08), ["Au"], [[0, 0, 0]])
    if name == "AuAl2":  # fluorite (CaF2)
        return Structure.from_spacegroup("Fm-3m", cubic(6.00), ["Au", "Al"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    if name == "Fe2O3":  # corundum
        return Structure.from_spacegroup("R-3c", Lattice.hexagonal(5.035, 13.747), ["Fe", "O"],
                                         [[0, 0, 0.3553], [0.3059, 0, 0.25]])
    if name == "NiO":  # rock salt
        return Structure.from_spacegroup("Fm-3m", cubic(4.18), ["Ni", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    if name == "MnSi":  # B20
        return Structure.from_spacegroup("P2_13", cubic(4.56), ["Mn", "Si"], [[0.137] * 3, [0.845] * 3])
    if name in ("IrO2", "WO2"):  # rutile
        metal, a, c = ("Ir", 4.50, 3.15) if name == "IrO2" else ("W", 4.86, 2.77)
        return Structure.from_spacegroup("P4_2/mnm", Lattice.tetragonal(a, c), [metal, "O"],
                                         [[0, 0, 0], [0.3077, 0.3077, 0]])
    raise KeyError(name)


# -- the ladder follows BMD's treatments ---------------------------------------------


@pytest.mark.parametrize(("name", "elements", "counts", "treatments"), [
    ("Au", ("Au",), (1,), ["soc.heavy_elements"]),
    ("AuAl2", ("Au", "Al"), (1, 2), ["soc.heavy_elements"]),
    ("Fe2O3", ("Fe", "O"), (2, 3), ["spin.composition_screen", "dftu.mp_oxide_fluoride"]),
    ("NiO", ("Ni", "O"), (1, 1), ["spin.composition_screen", "dftu.mp_oxide_fluoride"]),
    ("MnSi", ("Mn", "Si"), (1, 1), ["spin.composition_screen"]),
    ("IrO2", ("Ir", "O"), (1, 2), ["spin.composition_screen", "soc.heavy_elements"]),
    ("WO2", ("W", "O"), (1, 2), ["dftu.mp_oxide_fluoride", "soc.heavy_elements"]),
])
def test_ranking_and_last_relaxation_step_equal_an_ordinary_bmd_calculation(name, elements, counts, treatments):
    """Step 4 is exactly what BMD writes for an ordinary calculation of a multi-atom cell, step 5
    the same calculation's Static Energy without SOC, and the bridge's MAGMOM equals the ordinary
    MAGMOM for those atoms."""

    structure = _prototype(name)
    species = [site.specie.symbol for site in structure]
    pass_1, _, applied = _ordinary_stage_incars(structure)
    _, static, _ = _ordinary_stage_incars(structure, without_soc=True)
    assert sorted(applied) == sorted(treatments)
    assert not static.get("LSORBIT")
    ladder = _ladder(elements, counts)
    step_4, step_5 = _expected_ladder_steps(pass_1, static, elements)
    assert dict(ladder[3].settings) == step_4
    assert dict(ladder[4].settings) == step_5
    counts_in_cell = [species.count(element) for element in elements]
    for step, ordinary in ((ladder[3], pass_1), (ladder[4], static)):
        if "MAGMOM" in ordinary and (ordinary.get("ISPIN") == 2 or ordinary.get("LSORBIT")):
            line = magmom_line(list(step.start_moments.items()), list(elements), counts_in_cell)
            written = []
            for word in line.split("=", 1)[1].split():
                n, _, value = word.rpartition("*")
                written += [float(value)] * (int(n) if n else 1)
            flat = [float(x) for site in ordinary["MAGMOM"] for x in (site if isinstance(site, list) else [site])]
            assert written == flat
        else:
            assert step.start_moments is None


@pytest.mark.parametrize("elements", [("Au",), ("Au", "Al"), ("Au", "Si")])
def test_soc_is_left_to_the_finalists(elements):
    # INCAR policy v4: no step of a search carries SOC; every finalist gets BMD's SOC static.
    ladder = _ladder(elements)
    assert [step.noncollinear for step in ladder] == [False] * 5
    for step in ladder:
        assert not set(SOC_TAGS) & set(step.settings) and step.settings["ISPIN"] == 1
        assert step.start_moments is None and "MAGMOM" not in step.settings
    assert ladder[4].settings["ISMEAR"] == -5


def test_spin_and_dft_u_reach_every_relaxation_step():
    ladder = _ladder(("Fe", "O"), (2, 3))
    for step in ladder:
        assert step.settings["ISPIN"] == 2 and step.settings["LDAU"] is True
        assert step.settings["LDAUU"] == [5.3, 0] and step.settings["LDAUL"] == [2, 0]
        assert step.settings["LMAXMIX"] == 4
        assert step.start_moments == {"Fe": 5.0, "O": 0.6}
        assert not step.noncollinear
    # The manual steps keep their own settings; only the treatment is added.
    manual = incar_policy.MANUAL_STEPS[0]
    assert {k: ladder[0].settings[k] for k in manual if k != "ENCUT"} == {k: v for k, v in manual.items() if k != "ENCUT"}


def test_dft_u_follows_the_composition_not_one_atom_of_each():
    # WO2 (W4+, d2): BMD applies DFT+U. WO3 (d0) is excluded by BMD's rule. One W + one O would be neither.
    assert _ladder(("W", "O"), (1, 2))[3].settings.get("LDAU") is True
    assert "LDAU" not in _ladder(("W", "O"), (1, 3))[3].settings


def test_compositions_without_treatments_have_no_record_and_unchanged_steps():
    for elements in (("Si",), ("Li", "O"), ("Mg", "Si", "O")):
        record = incar_policy.search_cutoff_record(elements)
        assert incar_policy.treatments_record(record) is None
        assert "bmd_treatments" not in incar_policy.incar_policy_record(record)
        assert all(step.start_moments is None and not step.noncollinear and not step.treatment_keys
                   for step in incar_policy.incar_ladder(record))


def test_treatments_record_states_executables_and_moments():
    record = incar_policy.treatments_record(incar_policy.search_cutoff_record(["Ir", "O"]), counts=[1, 2])
    assert [t["consideration_id"] for t in record["applied"]] == ["spin.composition_screen", "soc.heavy_elements"]
    assert [row["executable"] for row in record["steps"]] == ["vasp_std"] * 5  # SOC: finalists only
    assert NONCOLLINEAR_EXECUTABLE not in [row["executable"] for row in record["steps"]]
    assert record["steps"][0]["start_moments"] == {"Ir": 0.6, "O": 0.6}
    assert record["steps"][4]["start_moments"] == {"Ir": 0.6, "O": 0.6}
    assert "except SOC" in record["rule"]
    assert record["verified_on_power"] is False


def test_executables_are_bmds():
    from backend.workflows import VASP_NCL_EXECUTABLE, VASP_STANDARD_EXECUTABLE

    from backend.structure_search.bridge import launcher

    assert (launcher.STD_EXECUTABLE, launcher.NONCOLLINEAR_EXECUTABLE) == (VASP_STANDARD_EXECUTABLE, VASP_NCL_EXECUTABLE)
    assert (incar_policy.STANDARD_EXECUTABLE, incar_policy.NONCOLLINEAR_EXECUTABLE) == (
        VASP_STANDARD_EXECUTABLE, VASP_NCL_EXECUTABLE)


def test_forbidden_keys_only_where_a_treatment_sets_them_and_vectors_as_vasp_reads_them():
    with pytest.raises(ValueError, match="LSORBIT"):
        incar_policy.render_incar({"LSORBIT": True})
    with pytest.raises(ValueError, match="LDAU"):
        incar_policy.render_incar({"LDAU": True}, treatment_keys={"LSORBIT"})
    assert incar_policy.render_incar({"LSORBIT": True, "SAXIS": [0, 0, 1]}, treatment_keys={"LSORBIT", "SAXIS"}) == (
        "LSORBIT = .TRUE.\nSAXIS = 0 0 1\n"
    )
    with pytest.raises(ValueError, match="MAGMOM"):
        incar_policy.render_incar({"MAGMOM": "3*0"}, treatment_keys={"MAGMOM"})


# -- plans -------------------------------------------------------------------------


@pytest.mark.parametrize("formula", ["Au", "AuAl2", "Fe2O3", "NiO", "IrO2", "MnSi", "WO2"])
def test_treated_formula_plans_prepare_and_verify(tmp_path, formula):
    plan = build_search_plan_from_formula(formula, generator=GENERATOR)
    record = plan.record
    assert record["admission"]["decision"] == "admitted"
    treatments = record["screening_and_ranking"]["bmd_treatments"]
    assert treatments["applied"]
    assert "BMD's automatic treatments" in record["search"]["theory"]
    texts = {name: entry["text"] for name, entry in record["incar_files"].items()}
    assert all("MAGMOM" not in text for text in texts.values())
    destination = tmp_path / "search"
    prepare_search_directory(plan, destination, bridge_path="/bmd/placeholder/bmd_bridge.sh", generator=GENERATOR)
    verify_prepared_directory(destination)


def test_si_plans_keep_their_inputs_byte_for_byte():
    """The Si2/Si8 searches: INCARs are the golden files; no treatments are recorded."""

    plan = build_search_plan_from_formula("Si", generator=GENERATOR)
    assert "bmd_treatments" not in plan.record["screening_and_ranking"]
    assert plan.record["search"]["theory"] == "plain PBE, non-magnetic"
    files = render_prepared_files(plan, bridge_path="/bmd/placeholder/bmd_bridge.sh", generator=GENERATOR)
    for n in range(1, 6):
        assert files[f"Specific/INCAR_{n}"] == (FIXTURES / "incar_Si" / f"INCAR_{n}").read_bytes()


def test_finalists_are_planned_as_ordinary_static_energy_calculations_without_d3():
    record = build_search_plan_from_formula("Si", generator=GENERATOR).record["refinement"]
    assert record["desired_output"] == "phase_diagram_static"
    assert record["final_static_dispersion"]["status"] == "applied"
    # PR C: finalists' statics follow the r2SCAN standard (MP24 KSPACING, no KPOINTS file)
    # under phase_diagram_static/2 (v1.11.0: ["bmd_compute.static_kpoints/1"]).
    assert record["protocols"] == ["bmd_compute.r2scan_standard/1", "bmd_compute.phase_diagram_static/2"]
    assert record["selection"]["energy_margin_mev_per_atom"] == 5.0
    assert "main.plan_calculation_request" in record["planned_by"]
    assert "needs_lab_decision" not in record


# -- launch bridge -------------------------------------------------------------------


def _settings(tmp_path, **overrides):
    values = dict(spool_dir=tmp_path / "spool", search_dir=tmp_path, max_parallel=2, ranks=48,
                  mem="200G", environment={})
    values.update(overrides)
    return LauncherSettings(**values)


AU_NCL = {5: [["Au", [0, 0, 0]]]}


def test_noncollinear_steps_run_vasp_ncl_and_others_vasp_std(tmp_path):
    settings = _settings(tmp_path, noncollinear_steps={5}, start_moments=AU_NCL)
    assert settings.argv_for_step(4)[-1] == "vasp_std"
    assert settings.argv_for_step(5) == ["srun", "--exact", "--mpi=pmi2", "-n", "48", "--mem=200G", "vasp_ncl"]
    pinned = _settings(tmp_path, launch_mode="mpirun_pinned", noncollinear_steps={5}, start_moments=AU_NCL)
    assert pinned.argv_for_step(5) == ["mpirun", "-n", "48", "vasp_ncl"]
    assert _settings(tmp_path).argv_for_step(5)[-1] == "vasp_std"


def test_launch_settings_are_checked(tmp_path):
    with pytest.raises(ValueError, match="vasp_std"):
        _settings(tmp_path, noncollinear_steps={5}, start_moments=AU_NCL,
                  command_template="srun -n {ranks} --mem={mem} my_vasp")
    with pytest.raises(ValueError, match="need start_moments"):
        _settings(tmp_path, noncollinear_steps={5})
    with pytest.raises(ValueError, match="three components"):
        _settings(tmp_path, noncollinear_steps={5}, start_moments={5: [["Au", 0.0]]})
    with pytest.raises(ValueError, match="each element once"):
        _settings(tmp_path, start_moments={1: [["Fe", 5], ["Fe", 5]]})


def test_launch_settings_from_a_plan_record():
    record = incar_policy.treatments_record(incar_policy.search_cutoff_record(["Fe", "O"]), counts=[2, 3])
    launch = treatment_launch_settings(record)
    assert launch["noncollinear_steps"] == frozenset()
    assert launch["start_moments"] == {n: [["Fe", 5.0], ["O", 0.6]] for n in range(1, 6)}
    assert treatment_launch_settings(None) == {"noncollinear_steps": frozenset(), "start_moments": {}}


POSCAR_AU4 = "Au4\n1.0\n4.08 0 0\n0 4.08 0\n0 0 4.08\nAu\n4\nDirect\n0 0 0\n.5 .5 0\n.5 0 .5\n0 .5 .5\n"
POSCAR_FE2O3 = "x\n1.0\n5 0 0\n0 5 0\n0 0 5\nFe O\n4 6\nDirect\n" + "0 0 0\n" * 10


def test_poscar_atom_count():
    assert poscar_atom_count(POSCAR_AU4) == 4
    assert poscar_atom_count("x\n1.0\n3 0 0\n0 3 0\n0 0 3\n2 4\nDirect\n") == 6  # VASP 4
    with pytest.raises(CandidateIncarError):
        poscar_atom_count("x\n1.0\n3 0 0\n")


def test_magmom_lines():
    assert magmom_line([("Au", (0.0, 0.0, 0.0))], ["Au"], [4]) == "MAGMOM = 12*0"
    assert magmom_line([("Fe", 5.0), ("O", 0.6)], ["Fe", "O"], [4, 6]) == "MAGMOM = 4*5 6*0.6"
    assert magmom_line([("Ir", (0.0, 0.0, 0.6)), ("O", (0.0, 0.0, 0.6))], None, [1, 1]) == "MAGMOM = 2*0 0.6 2*0 0.6"
    with pytest.raises(CandidateIncarError, match="not the plan's elements"):
        magmom_line([("Fe", 5.0), ("O", 0.6)], ["O", "Fe"], [6, 4])


def test_start_moments_are_appended_per_candidate(tmp_path):
    (tmp_path / "POSCAR").write_text(POSCAR_AU4)
    (tmp_path / "INCAR").write_text("LSORBIT = .TRUE.\nLNONCOLLINEAR = .TRUE.\nKPAR = 4\n")
    assert complete_candidate_incar(tmp_path, [("Au", (0.0, 0.0, 0.0))], noncollinear=True) == "MAGMOM = 12*0"
    assert (tmp_path / "INCAR").read_text().endswith("KPAR = 4\nMAGMOM = 12*0\n")
    (tmp_path / "POSCAR").write_text(POSCAR_FE2O3)
    (tmp_path / "INCAR").write_text("ISPIN = 2\nLDAU = .TRUE.")
    assert complete_candidate_incar(tmp_path, [("Fe", 5.0), ("O", 0.6)], noncollinear=False) == "MAGMOM = 4*5 6*0.6"
    assert (tmp_path / "INCAR").read_text() == "ISPIN = 2\nLDAU = .TRUE.\nMAGMOM = 4*5 6*0.6\n"


@pytest.mark.parametrize(("incar", "noncollinear", "message"), [
    ("ISPIN = 1\n", True, "does not set LSORBIT"),
    ("LSORBIT = .TRUE.\nLNONCOLLINEAR = .TRUE.\nMAGMOM = 12*1\n", True, "already sets MAGMOM"),
    ("LDAU = .TRUE.\n", False, "does not set ISPIN"),
])
def test_an_incar_that_cannot_be_completed_is_refused(tmp_path, incar, noncollinear, message):
    (tmp_path / "POSCAR").write_text(POSCAR_AU4)
    (tmp_path / "INCAR").write_text(incar)
    with pytest.raises(CandidateIncarError, match=message):
        complete_candidate_incar(tmp_path, [("Au", (0.0, 0.0, 0.0) if noncollinear else 0.6)], noncollinear=noncollinear)
    assert (tmp_path / "INCAR").read_text() == incar


def _rig(tmp_path):
    from test_structure_search_bridge_end_to_end_fake import Rig

    return Rig(tmp_path)


def _fake_search(rig, specific: Path, *, structures=2, steps=5, **settings) -> dict:
    from test_structure_search_bridge_end_to_end_fake import BRIDGE

    status = run_search(
        [sys.executable, str(BRIDGE_FIXTURES / "fake_uspex.py"), "--search-dir", str(rig.search),
         "--bridge", BRIDGE, "--structures", str(structures), "--steps", str(steps), "--parallel", "2",
         "--specific", str(specific)],
        rig.bridge_environment(), rig.search, rig.settings(max_parallel=2, **settings),
        master_log=rig.root / "master.log",
    )
    assert status == 0, (rig.root / "master.log").read_text()
    return json.loads((rig.search / "fake_uspex_results.json").read_text())


def _specific(tmp_path, plan) -> Path:
    specific = tmp_path / "Specific"
    specific.mkdir()
    for name, entry in plan.record["incar_files"].items():
        (specific / name).write_text(entry["text"])
    return specific


def test_fake_au_search_runs_every_step_collinear(tmp_path):
    """INCAR policy v4: an Au search carries no SOC, so every step runs vasp_std with nothing
    appended, through the real bridge with fake VASP; SOC is left to the finalists."""

    plan = build_search_plan_from_formula("Au", generator=GENERATOR)
    launch = treatment_launch_settings(plan.record["screening_and_ranking"]["bmd_treatments"])
    assert launch["noncollinear_steps"] == frozenset()
    assert not launch["start_moments"]
    rig = _rig(tmp_path / "rig")
    results = _fake_search(rig, _specific(tmp_path, plan), **launch)
    for name, result in results.items():
        assert result["exit_codes"] == [0] * 5 and len(result["energies"]) == 5
        launches = [json.loads(line) for line in (rig.search / name / "bmd_launch.jsonl").read_text().splitlines()]
        assert [record["argv"][-1] for record in launches] == ["vasp_std"] * 5
        assert [record.get("incar_appended") for record in launches] == [None] * 5
    # Provenance: every step's archived record holds the INCAR VASP ran.
    records = [json.loads(path.read_text()) for path in (rig.search / "bmd_evidence" / "steps").glob("*/record.json")]
    assert len(records) == 10
    for record in records:
        archived = (rig.search / "bmd_evidence" / "steps" / record["id"] / "INCAR").read_text()
        assert record["input_incar"]["archived"] is True
        assert "incar_appended" not in record["launch"] and "MAGMOM" not in archived
    for run in rig.srun_records():
        assert run["argv"][-1] == "vasp_std" and "LSORBIT" not in run["incar"] and "MAGMOM" not in run["incar"]
        if run["key"].endswith(":5"):
            assert "ISMEAR = -5" in run["incar"]


def test_fake_spin_search_writes_moments_on_every_step(tmp_path):
    plan = build_search_plan_from_formula("MnSi", generator=GENERATOR)
    launch = treatment_launch_settings(plan.record["screening_and_ranking"]["bmd_treatments"])
    # The fake candidate has only Si atoms: keep the Si moment of the plan.
    launch["start_moments"] = {step: [pair for pair in pairs if pair[0] == "Si"]
                               for step, pairs in launch["start_moments"].items()}
    rig = _rig(tmp_path / "rig")
    results = _fake_search(rig, _specific(tmp_path, plan), **launch)
    assert all(result["exit_codes"] == [0] * 5 for result in results.values())
    for run in rig.srun_records():
        assert run["argv"][-1] == "vasp_std"
        assert "ISPIN = 2" in run["incar"] and run["incar"].endswith("MAGMOM = 0.6\n")


def test_fake_si_search_is_unchanged(tmp_path):
    plan = build_search_plan_from_formula("Si", generator=GENERATOR)
    launch = treatment_launch_settings(plan.record["screening_and_ranking"].get("bmd_treatments"))
    rig = _rig(tmp_path / "rig")
    results = _fake_search(rig, _specific(tmp_path, plan), **launch)
    assert all(result["exit_codes"] == [0] * 5 for result in results.values())
    assert {run["argv"][-1] for run in rig.srun_records()} == {"vasp_std"}
    assert not any("MAGMOM" in run["incar"] for run in rig.srun_records())


def test_a_step_whose_incar_cannot_be_completed_fails_the_candidate_without_starting_vasp(tmp_path):
    specific = tmp_path / "Specific"
    specific.mkdir()
    (specific / "INCAR_2").write_text("LSORBIT = .TRUE.\nLNONCOLLINEAR = .TRUE.\nMAGMOM = 3*1\n")
    rig = _rig(tmp_path / "rig")
    from test_structure_search_bridge_end_to_end_fake import BRIDGE

    status = run_search(
        [sys.executable, str(BRIDGE_FIXTURES / "fake_uspex.py"), "--search-dir", str(rig.search),
         "--bridge", BRIDGE, "--structures", "1", "--steps", "2", "--parallel", "1", "--specific", str(specific)],
        rig.bridge_environment(), rig.search,
        rig.settings(max_parallel=1, noncollinear_steps=frozenset({2}), start_moments={2: [["Si", [0, 0, 0]]]}),
        master_log=rig.root / "master.log",
    )
    assert status == 0
    results = json.loads((rig.search / "fake_uspex_results.json").read_text())
    assert results["CalcFold1"]["exit_codes"] == [0, 126]
    assert len(rig.srun_records()) == 1  # step 2 never started VASP
    assert "already sets MAGMOM" in [d for d in rig.done_files() if d["status"] == "126"][0]["reason"]


def test_a_soc_search_job_refuses_to_start_without_vasp_ncl(tmp_path):
    from backend.structure_search.job import require_noncollinear_executable

    require_noncollinear_executable(frozenset(), {"PATH": str(tmp_path)})  # Si: nothing needed
    with pytest.raises(ValueError, match="vasp_ncl is not on the VASP step PATH"):
        require_noncollinear_executable(frozenset({5}), {"PATH": str(tmp_path)})
    program = tmp_path / "vasp_ncl"
    program.write_text("#!/bin/sh\n")
    program.chmod(0o755)
    require_noncollinear_executable(frozenset({5}), {"PATH": str(tmp_path)})
