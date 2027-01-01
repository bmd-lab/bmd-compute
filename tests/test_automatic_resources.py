"""Automatic execution resource selection (R1).

Planning only: nothing here contacts POWER, opens SSH, calls SLURM or writes
calculation files.
"""

from __future__ import annotations

import json
import re
import warnings

import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp import Poscar
from starlette.requests import Request

import main
import test_automatic_soc as soc_cases
import test_input_reference_contract as reference_cases
from backend.calculations import automatic_resources as auto
from backend.calculations.registry import CalculationValidationError
from backend.calculations.resources import ALLOWED_MEMORY_GB, ExecutionResources, walltime_seconds
from backend.config import DEFAULT_ACCOUNT, DEFAULT_PARTITION, DEFAULT_QOS
from backend.remote import BatchSubmissionRequest
from backend.submission import (
    build_sbatch_script,
    build_submission_command,
    build_standalone_slurm_example,
    create_submission_spec,
)
from compute_api.plan_digest import PLAN_DIGEST_VERSION, compute_plan_digest, policy_versions
from compute_api.projection import plan_stage_previews


SI_POSCAR = reference_cases.SI_POSCAR
NIO_POSCAR = reference_cases.NIO_POSCAR
BI2SE3_POSCAR = soc_cases.BI2SE3_POSCAR
_SI_CONVENTIONAL = Structure.from_spacegroup("Fd-3m", Lattice.cubic(5.43), ["Si"], [[0, 0, 0]])
SI8_POSCAR = Poscar(_SI_CONVENTIONAL).get_str()
SI64_POSCAR = Poscar(_SI_CONVENTIONAL * (2, 2, 2)).get_str()


# The calibrated PBE model's workload: a PBE Static Energy. From v2.0.0 Energy
# only is the r2SCAN standard (r2SCAN spec PR 4), and from PR 5 so is the
# phase-diagram static, so no Desired Output is a lone PBE static and D1
# admits a Custom PBE static only before a PBE analysis. ``PBE_STATIC`` is
# therefore a Custom spin-polarised PBE static followed by a PBE DOS (stage 1
# is v1.11.0's Energy only static for these structures; the DOS stage is
# extrapolated, so the plan gets the 24 h floor and the DOS may decide the
# memory). Custom stages get no automatic treatments: +U is set explicitly
# (``_pbe_static("dft_u")``) and SOC cannot be (PBE DOS refuses it).
# (v1.11.0: energy_only; PR 4: phase_diagram_static.)
PBE_STATIC = "custom_pbe_static_then_pbe_dos"


@pytest.fixture(scope="module", autouse=True)
def _admit_pbe_plans():
    """Admit the calibrated model's PBE plans, as v2.0.0 did.

    PBE is refused for new calculations since r2SCAN spec section 13 (v3.0.0).
    The calibrated PBE memory and walltime model stays: it is the floor of the
    r2SCAN and PBEsol requests (``test_r2scan_memory_never_falls_below_the_pbe_model_for_the_same_cell``),
    and the resource mechanics tested here do not depend on the theory. These
    plans are therefore built with the retired-theory check switched off; every
    other admission rule still applies. How PBEsol itself is sized is pinned by
    ``test_pbesol_stages_are_sized_as_the_r2scan_standard_is``.
    """

    from backend.calculations import admission

    patch = pytest.MonkeyPatch()
    patch.setattr(admission, "require_current_theories", lambda workflow: workflow)
    yield
    patch.undo()


def _pbe_static(*modifiers):
    stage_modifiers = ["spin_polarized", *modifiers]
    return {"stages": [_stage("static", "pbe", stage_modifiers), _stage("dos", "pbe", stage_modifiers)]}


def _plan(structure=SI_POSCAR, desired_output=PBE_STATIC, custom=None, resources=None):
    if desired_output == PBE_STATIC and custom is None:
        custom = _pbe_static()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return main.plan_calculation_request(
            structure_text=structure,
            fmt="poscar",
            desired_output=None if custom is not None else desired_output,
            custom_workflow=custom,
            resources=resources,
        )


def _selection(plan):
    return plan.submission_spec["flow_spec"]["resource_selection"]


def _estimate(plan):
    return _selection(plan)["walltime_estimate"]


def _hours(plan) -> float:
    return walltime_seconds(plan.execution_resources.walltime) / 3600


def _stage(stage_type, theory, modifiers=()):
    return {"stage_type": stage_type, "theory": theory, "modifiers": list(modifiers), "options": {}}


def _request(path):
    return Request({"type": "http", "method": "POST", "path": path, "headers": []})


def _build(structure=SI_POSCAR, workflow=PBE_STATIC, cpus="", memory_gb="", walltime=""):
    workflow_spec_json = None
    if workflow == PBE_STATIC:
        workflow, workflow_spec_json = None, json.dumps(_pbe_static())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        response = main.build_workflow(
            _request("/build-workflow"),
            structure=structure,
            fmt="poscar",
            purpose=None,
            theory=None,
            modifiers=None,
            cpus=cpus,
            memory_gb=memory_gb,
            walltime=walltime,
            queue=None,
            workflow_spec_json=workflow_spec_json,
            workflow=workflow,
            method=None,
        )
    assert response.status_code == 200, response.context.get("calculation_error")
    return response.context


@pytest.fixture(scope="module")
def plans():
    return {
        "si2_static": _plan(),
        "si64_static": _plan(SI64_POSCAR),
        "si2_relax": _plan(desired_output="relaxed_structure"),
        "nio_static": _plan(NIO_POSCAR, custom=_pbe_static("dft_u")),
        "si2_hse_dos": _plan(desired_output="electronic_dos"),
        "si8_hse_band": _plan(SI8_POSCAR, desired_output="electronic_band_structure"),
        "si2_phonons": _plan(desired_output="phonons"),
    }


# ------------------------------------------------------------ descriptors


def test_descriptors_reproduce_recorded_outcar_quantities(plans):
    # Telemetry 2026-10-16: Si2 7x7x7 Gamma mesh -> 20 irreducible k-points,
    # 32^3 FFT at ENCUT 620; the Si64 phonon supercell -> 6 k-points,
    # 168 bands, 96^3 FFT at ENCUT 700. Since the common settings (Lee Burton,
    # 28 Dec 2026) every stage runs at 680 eV, so the recorded FFT grids are
    # reproduced by the same fft_grid at the recorded cutoffs, and the planned
    # descriptors are checked against it at 680 eV. History: up to v1.11.0
    # (feb3628) the plans themselves ran at 620 eV (static) and at the
    # adaptive geometry convergence's probe cutoff (phonon forces; 700 eV
    # with SYNTHETIC metadata E0 = 300 eV), so they matched the records directly.
    si2_abc = Structure.from_str(SI_POSCAR, fmt="poscar").lattice.abc
    si64_abc = Structure.from_str(SI64_POSCAR, fmt="poscar").lattice.abc
    assert auto.fft_grid(si2_abc, 620) == (32, 32, 32)
    assert auto.fft_grid(si64_abc, 700) == (96, 96, 96)

    # The static now uses BMD's static k-point standard: Si2 gets a 16x16x16
    # Gamma mesh, for which VASP reported NKPTS = 145 (POWER job 24130989,
    # 15 Dec 2026, Si primitive cell at spacing 0.020 1/A).
    si2 = _estimate(plans["si2_static"])["stages"][0]["descriptors"]
    assert si2["kpoints"] == 145
    assert si2["fft_grid"] == list(auto.fft_grid(si2_abc, 680))
    assert si2["electrons"] == 8
    phonon = _estimate(plans["si2_phonons"])["stages"][2]["descriptors"]
    assert (phonon["kpoints"], phonon["bands"]) == (6, 168)
    assert phonon["fft_grid"] == list(auto.fft_grid(si64_abc, 680))
    assert phonon["calculations"] == 1


def test_default_band_rule_matches_vasp_for_recorded_systems():
    # Cu20Mn4 spin-polarised: NELECT 272, NMAG 32 -> 179 -> 180 with 3 band groups.
    assert auto.round_to_band_groups(
        auto.default_bands(272, 24, spin_polarized=True, soc=False, magnetisation=32.0), cpus=24, ncore=8
    ) == 180
    # Fe12O18 with SOC: NELECT 204, NMAG 70.8 -> 2 x 157 -> 315.
    assert auto.round_to_band_groups(
        auto.default_bands(204, 30, spin_polarized=True, soc=True, magnetisation=70.8), cpus=24, ncore=8
    ) == 315


def test_fft_grid_matches_recorded_grids():
    assert auto.fft_grid((3.8673,) * 3, 620.0) == (32, 32, 32)
    assert auto.fft_grid((5.43,) * 3, 620.0) == (48, 48, 48)


def test_an_unsizable_stage_gets_the_unknown_fallback():
    class Broken:
        incar = {}
        poscar = None

    stage = main.WorkflowSpec.from_dict({"stages": [_stage("static", "pbe")]}).stages[0]
    record = auto.estimate_stage({"index": 1, "stage_spec": stage, "input_set": Broken()}, cpus=24, potcar_functional="PBE_64")
    assert record["class"] == auto.STAGE_UNKNOWN_FALLBACK
    assert record["seconds"] == 72 * 3600
    estimate = auto.estimate_walltime([{"index": 1, "stage_spec": stage, "input_set": Broken()}])
    assert estimate["basis"] == auto.BASIS_FALLBACK
    assert estimate["walltime"] == "73:00:00"


# ------------------------------------------------------------ recommendations


def test_cpus_are_the_default_and_memory_is_the_measured_envelope(plans):
    # r2SCAN spec PR 5: the PBE statics are Custom static + PBE DOS plans, whose
    # extrapolated DOS stage decides 16 GB for Si2 and NiO; the static stage keeps
    # its calibrated 8 GB (v1.11.0 and PR 4: 8 GB for the lone static).
    expected_memory = {
        "si2_static": 16,
        "si64_static": 48,  # P = k-points x atoms x grid above the measured range: extrapolated
        # Relaxed structure is the r2SCAN standard from v2.0.0 (r2SCAN spec PR 4):
        # PBEsol and r2SCAN have no memory model, 128 GB fallback.
        "si2_relax": 128,
        "nio_static": 16,
        "si2_hse_dos": 128,  # hybrid: no memory model, 128 GB fallback
        "si8_hse_band": 128,
        # PBEsol phonons (r2SCAN spec section 13): PBEsol has no memory model,
        # 128 GB fallback until A8 measures it. History: v2.0.0 (PBE, at the
        # common 680 eV, inside the measured range) 16 GB; up to v1.11.0
        # (feb3628) the forces ran at the adaptive geometry convergence's probe
        # cutoff (850 eV with the tests' synthetic metadata), extrapolated to 32 GB.
        "si2_phonons": 128,
    }
    for name, plan in plans.items():
        assert plan.execution_resources.cpus == 24
        assert plan.execution_resources.memory_gb == expected_memory[name], name
        assert _selection(plan)["fields"]["cpus"]["source"] == "automatic"
        assert _selection(plan)["fields"]["memory_gb"]["source"] == "automatic"
    for name in ("si2_static", "nio_static"):
        assert _memory(plans[name])["stages"][0]["memory_gb"] == 8, name


def test_recommendations_vary_with_computational_workload(plans):
    # r2SCAN spec PR 5: every plan with a PBE static now ends in an extrapolated
    # PBE DOS and gets the 24 h workflow floor, so the workload is compared on the
    # calibrated static stage itself (v1.11.0 and PR 4: plan walltimes, si2 static
    # below si64 static, the phonons and the relaxation).
    def static_seconds(name):
        return _estimate(plans[name])["stages"][0]["seconds"]

    assert static_seconds("si2_static") < static_seconds("si64_static")
    def plan_seconds(name):
        return sum(stage["seconds"] for stage in _estimate(plans[name])["stages"])

    assert static_seconds("si2_static") < plan_seconds("si2_phonons")
    assert static_seconds("si2_static") < plan_seconds("si2_relax")
    # Same atom count, different cost: the descriptor, not the atom count, decides.
    si2 = _estimate(plans["si2_static"])["stages"][0]
    nio = _estimate(plans["nio_static"])["stages"][0]
    assert si2["descriptors"]["atoms"] == nio["descriptors"]["atoms"]
    assert si2["descriptors"]["descriptor"] != nio["descriptors"]["descriptor"]
    assert si2["seconds"] != nio["seconds"]


def test_small_pbe_calculations_receive_shorter_walltimes_than_hybrid_workflows(plans):
    for pbe in ("si2_static", "si64_static", "si2_relax", "nio_static", "si2_phonons"):
        for hybrid in ("si2_hse_dos", "si8_hse_band"):
            assert _hours(plans[pbe]) < _hours(plans[hybrid]), (pbe, hybrid)
    assert _hours(plans["si2_hse_dos"]) < _hours(plans["si8_hse_band"])


def test_calibrated_pbe_plans_are_empirical_estimates(plans):
    # si2_relax is the r2SCAN standard from v2.0.0 (r2SCAN spec PR 4):
    # test_r2scan_standard_is_sized_on_its_kspacing_mesh_and_extrapolated.
    # r2SCAN spec section 13: the phonons are PBEsol, outside the PBE
    # calibration, so no Desired Output is calibrated any more (v2.0.0: the
    # PBE phonons, empirical, every stage calibrated).
    estimate = _estimate(plans["si2_phonons"])
    assert estimate["basis"] != auto.BASIS_EMPIRICAL
    assert auto.STAGE_CALIBRATED not in {stage["class"] for stage in estimate["stages"]}
    # r2SCAN spec PR 5: the PBE static stage stays calibrated, but its Custom
    # plan ends in an extrapolated PBE DOS, so the plan is a conservative
    # fallback with the 24 h floor (v1.11.0 and PR 4: the lone static,
    # empirical, 01:00:00).
    for name in ("si2_static", "si64_static", "nio_static"):
        estimate = _estimate(plans[name])
        assert [stage["class"] for stage in estimate["stages"]] == [auto.STAGE_CALIBRATED, auto.STAGE_EXTRAPOLATED], name
        assert estimate["basis"] == auto.BASIS_FALLBACK, name
        assert plans[name].execution_resources.walltime == "24:00:00", name
    # The Si2 static stage alone still fits in one hour.
    assert _estimate(plans["si2_static"])["stages"][0]["seconds"] < 3600


def test_r2scan_standard_is_sized_on_its_kspacing_mesh_and_extrapolated(plans):
    # Automatic resources policy 4 (r2SCAN spec PR 4): the MP24 jobs write no
    # KPOINTS; the mesh is VASP's KSPACING mesh at 0.22 1/A (Si2: 10x10x10
    # Gamma-centred, 47 irreducible k-points), and r2SCAN/PBEsol cost is
    # extrapolated from the PBE envelope until V0 measures it.
    for name, jobs in (("si2_relax", 2), ("si2_energy", 1), ("si2_relaxed_energy", 3)):
        plan = plans[name] if name in plans else _plan(
            desired_output={"si2_energy": "energy_only", "si2_relaxed_energy": "relaxed_energy"}[name]
        )
        estimate = _estimate(plan)
        assert len(estimate["stages"]) == jobs, name
        for stage in estimate["stages"]:
            assert stage["class"] == auto.STAGE_EXTRAPOLATED, name
            assert stage["descriptors"]["kspacing_sized_at"] == auto.KSPACING_SIZING == 0.22
            assert stage["descriptors"]["kpoints"] == 47
            assert stage["descriptors"]["encut_ev"] == 680
            assert "is not calibrated" in stage["reason"]
        assert estimate["basis"] == auto.BASIS_FALLBACK
        assert _hours(plan) >= 24
        assert plan.execution_resources.memory_gb == auto.AUTOMATIC_MEMORY_GB
    assert auto.kspacing_mesh(_plan(desired_output="energy_only").structure, 0.22) == [10, 10, 10]


def test_magnetic_dft_u_plan_is_sized_as_spin_polarised(plans):
    descriptors = _estimate(plans["nio_static"])["stages"][0]["descriptors"]
    assert descriptors["dft_u"] is True
    assert descriptors["spin_polarized"] is True


def test_hybrid_stages_use_identified_fallbacks_not_the_pbe_model(plans):
    stages = _estimate(plans["si2_hse_dos"])["stages"]
    # r2SCAN spec PR 7: the relaxations are the r2SCAN standard's, which are
    # extrapolated, not calibrated (until then two calibrated PBE relaxations).
    assert [stage["class"] for stage in stages] == [
        auto.STAGE_EXTRAPOLATED,
        auto.STAGE_EXTRAPOLATED,
        auto.STAGE_HYBRID_FALLBACK,
        auto.STAGE_HYBRID_FALLBACK,
    ]
    # v2.0.0: no worst-case adaptive geometry convergence stages (v1.11.0:
    # three more calibrated stages, probe, refinement and probe).
    assert all("geometry_convergence_role" not in stage for stage in stages)
    assert stages[2]["seconds"] == 36 * 3600
    assert "HSE06" in stages[2]["reason"]
    assert _estimate(plans["si2_hse_dos"])["basis"] == auto.BASIS_FALLBACK
    assert "Conservative fallback" in _estimate(plans["si2_hse_dos"])["explanation"]


def test_hybrid_with_soc_uses_the_longest_fallback():
    seconds, reason = auto.hybrid_fallback_seconds({"soc": True, "descriptor": 1e8})
    assert seconds == 21 * 24 * 3600
    assert "SOC" in reason


def test_out_of_domain_pbe_uses_a_generous_fallback():
    # Bi2Se3's PBE static: cost descriptor above the calibrated range (collinear
    # from r2SCAN spec PR 5, the Custom static + DOS; v1.11.0 and PR 4: with automatic SOC).
    plan = _plan(BI2SE3_POSCAR)
    stage = _estimate(plan)["stages"][0]
    assert stage["class"] == auto.STAGE_EXTRAPOLATED
    assert "calibrated" in stage["reason"]
    assert stage["extrapolation_factor"] == auto.EXTRAPOLATION_FACTOR == 2.0
    assert _hours(plan) >= 24
    # PBE DOS is not a calibrated stage type.
    custom = _plan(custom={"stages": [_stage("static", "pbe"), _stage("dos", "pbe")]})
    assert [stage["class"] for stage in _estimate(custom)["stages"]] == [
        auto.STAGE_CALIBRATED,
        auto.STAGE_EXTRAPOLATED,
    ]
    assert _estimate(custom)["minimum_floor_applied"] is True
    assert custom.execution_resources.walltime == "24:00:00"


def test_walltime_rounding_floor_and_qos_cap():
    assert auto.round_walltime_seconds(10) == (3600, False)
    assert auto.round_walltime_seconds(3601) == (3600 + 900, False)
    assert auto.round_walltime_seconds(30 * 3600 + 1) == (31 * 3600, False)
    assert auto.round_walltime_seconds(200 * 24 * 3600) == (100 * 24 * 3600, True)


def test_long_walltimes_are_requested_without_a_72_hour_ceiling():
    plan = _plan(SI64_POSCAR, desired_output="relaxed_structure")
    assert _hours(plan) > 72
    assert plan.submission_spec["cluster"]["qos"] == DEFAULT_QOS
    assert f"#SBATCH --time={plan.execution_resources.walltime}" in build_sbatch_script(plan.submission_spec)


# ------------------------------------------------------------ manual overrides


def test_explicit_values_are_kept_exactly_and_recorded_as_manual():
    plan = _plan(resources={"cpus": 48, "memory_gb": 256, "walltime": "05:30:00"})
    assert (plan.execution_resources.cpus, plan.execution_resources.memory_gb, plan.execution_resources.walltime) == (
        48,
        256,
        "05:30:00",
    )
    fields = _selection(plan)["fields"]
    assert {name: fields[name]["source"] for name in ("cpus", "memory_gb", "walltime")} == {
        "cpus": "manual",
        "memory_gb": "manual",
        "walltime": "manual",
    }
    # The automatic recommendation is still recorded for comparison (r2SCAN spec
    # PR 5: the Custom PBE static + DOS gets the 24 h floor; v1.11.0 and PR 4: 01:00:00).
    assert fields["walltime"]["recommended"] == "24:00:00"


def test_each_resource_can_be_overridden_individually():
    plan = _plan(resources={"walltime": "200:00:00"})
    assert plan.execution_resources.walltime == "200:00:00"
    assert plan.execution_resources.cpus == 24
    sources = {name: field["source"] for name, field in _selection(plan)["fields"].items()}
    assert sources == {"cpus": "automatic", "memory_gb": "automatic", "walltime": "manual", "queue": "automatic"}


def test_existing_explicit_requests_behave_unchanged():
    # Callers that pass ExecutionResources (every field explicit) keep them.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _summary, _calc, _inputs, spec = main.build_submission_state(
            structure_text=SI_POSCAR,
            fmt="poscar",
            workflow_spec=main.desired_output_workflow_spec("energy_only"),
            execution_resources=ExecutionResources(cpus=72, memory_gb=192, walltime="12:00:00"),
        )
    assert spec["resources"] == {"nodes": 1, "ntasks": 72, "mem_gb": 192, "walltime": "12:00:00"}


@pytest.mark.parametrize("walltime", ["72h", "1-00:00:00", "10:60:00", "2400:00:01", "00:00:00"])
def test_invalid_manual_walltimes_are_rejected_with_guidance(walltime):
    with pytest.raises(CalculationValidationError):
        _plan(resources={"walltime": walltime})


def test_browser_automatic_to_manual_and_back():
    # r2SCAN spec PR 5: the Custom PBE static + DOS's automatic walltime is the
    # 24 h floor (v1.11.0 and PR 4: the lone static's 01:00:00).
    automatic = _build()
    assert automatic["selected_resources"]["sources"]["walltime"] == "automatic"
    assert automatic["selected_resources"]["requested"]["walltime"] == ""
    assert automatic["submission_spec"]["resources"]["walltime"] == "24:00:00"

    manual = _build(walltime="10:00:00", cpus="48")
    assert manual["selected_resources"]["sources"]["walltime"] == "manual"
    assert manual["selected_resources"]["sources"]["memory_gb"] == "automatic"
    assert manual["submission_spec"]["resources"]["walltime"] == "10:00:00"
    assert manual["submission_spec"]["resources"]["ntasks"] == 48
    assert manual["selected_resources"]["recommended_walltime"] == "24:00:00"

    back = _build(walltime="", cpus="auto")
    assert back["selected_resources"]["sources"]["walltime"] == "automatic"
    assert back["submission_spec"]["resources"]["walltime"] == "24:00:00"
    assert back["submission_spec"]["resources"]["ntasks"] == 24


def test_browser_rendering_shows_automatic_choices_and_submitted_resources():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        response = main.build_workflow(
            _request("/build-workflow"),
            structure=SI_POSCAR,
            fmt="poscar",
            purpose=None,
            theory=None,
            modifiers=None,
            cpus="",
            memory_gb="",
            walltime="",
            queue=None,
            workflow_spec_json=None,
            workflow="electronic_dos",
            method=None,
        )
    html = response.body.decode()
    # The Hardware Specification shows the three resolved values; the
    # estimator basis stays in the plan record, not on the page.
    assert re.search(r'data-hardware-value="cpus">24<', html)
    assert re.search(r'data-hardware-value="memory_gb">128 GB<', html)
    # r2SCAN spec PR 7: the r2SCAN standard's two relaxations, extrapolated at
    # about 6 h each, 86:00:00 (until then two calibrated PBE passes, 76:00:00;
    # v1.11.0: the worst-case adaptive geometry convergence one more, 77:00:00).
    assert re.search(r'data-hardware-value="walltime" title="86:00:00">3 days 14 hours<', html)
    assert response.context["submission_spec"]["flow_spec"]["resource_selection"]["walltime_estimate"]["basis"] == "conservative_fallback"
    assert response.context["submission_spec"]["cluster"]["qos"] == "owner100d"
    # Prepare and Submit carry the requested (Automatic) values and the planned resources.
    assert html.count('name="planned_resources" value="cpus=24:automatic;memory_gb=128:automatic;walltime=86:00:00:automatic;') == 2


# ------------------------------------------------------------ consistency


def test_browser_and_machine_api_resolve_the_same_resources():
    for workflow in ("energy_only", "phonons", "electronic_band_structure"):
        ui = _build(workflow=workflow)
        api = _plan(desired_output=workflow)
        assert ui["submission_spec"]["resources"] == api.submission_spec["resources"]
        assert ui["submission_spec"]["cluster"]["qos"] == api.submission_spec["cluster"]["qos"]
        assert ui["submission_spec"]["flow_spec"]["resource_selection"] == _selection(api)


def test_plan_digest_is_deterministic_and_covers_the_resource_policy():
    first = _plan(desired_output="relaxed_structure")
    second = _plan(desired_output="relaxed_structure")

    def digest(plan):
        return compute_plan_digest(
            structure=plan.structure,
            submission_spec=plan.submission_spec,
            stage_previews=plan_stage_previews(plan),
        )

    assert digest(first) == digest(second)
    assert PLAN_DIGEST_VERSION == 2
    assert policy_versions()["automatic_resources"] == {"id": auto.POLICY_ID, "version": auto.POLICY_VERSION}
    # Choosing the recommended value manually is a different plan (manual source).
    manual = _plan(desired_output="relaxed_structure", resources={"walltime": first.execution_resources.walltime})
    assert manual.execution_resources == first.execution_resources
    assert digest(manual) != digest(first)


def test_prepare_refuses_resources_that_changed_since_planning(monkeypatch):
    built = _build()
    identity = built["submission_spec"]["submission"]
    monkeypatch.setattr(main, "prepare_remote_submission", lambda *a, **k: pytest.fail("prepared"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        response = main.prepare_remote(
            _request("/prepare-remote"),
            structure=SI_POSCAR,
            fmt="poscar",
            purpose=None,
            theory=None,
            modifiers=None,
            cpus="",
            memory_gb="",
            walltime="",
            queue=None,
            created_at=None,
            submission_attempt_id=identity["attempt_id"],
            submission_identity_token=identity["identity_token"],
            workflow_spec_json=None,
            workflow="energy_only",
            method=None,
            planned_resources=built["selected_resources"]["planned_token"].replace("01:00:00", "02:00:00"),
        )
    assert response.status_code == 400
    assert response.context["calculation_error"]["diagnostic"]["code"] == "planned_resources_changed"


def test_prepare_uses_the_resources_approved_at_planning(monkeypatch):
    built = _build(workflow="phonons")
    identity = built["submission_spec"]["submission"]
    captured = {}

    def fake_prepare(spec, **kwargs):
        captured["spec"] = spec
        return main.remembered_successful_preparation(spec)

    monkeypatch.setattr(main, "prepare_remote_submission", fake_prepare)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        response = main.prepare_remote(
            _request("/prepare-remote"),
            structure=SI_POSCAR,
            fmt="poscar",
            purpose=None,
            theory=None,
            modifiers=None,
            cpus="",
            memory_gb="",
            walltime="",
            queue=None,
            created_at=None,
            submission_attempt_id=identity["attempt_id"],
            submission_identity_token=identity["identity_token"],
            workflow_spec_json=None,
            workflow="phonons",
            method=None,
            planned_resources=built["selected_resources"]["planned_token"],
        )
    assert response.status_code == 200
    assert captured["spec"]["resources"] == built["submission_spec"]["resources"]
    assert captured["spec"]["submission"]["attempt_fingerprint"] == built["submission_spec"]["submission"]["attempt_fingerprint"]


# ------------------------------------------------------------ memory (policy 2)


SI40_POSCAR = Poscar(_SI_CONVENTIONAL * (5, 1, 1)).get_str()
SI216_POSCAR = Poscar(_SI_CONVENTIONAL * (3, 3, 3)).get_str()
AU_POSCAR = Poscar(Structure(Lattice([[0, 2.04, 2.04], [2.04, 0, 2.04], [2.04, 2.04, 0]]), ["Au"], [[0, 0, 0]])).get_str()


def _memory(plan):
    return _selection(plan)["fields"]["memory_gb"]


def _digest(plan):
    return compute_plan_digest(
        structure=plan.structure,
        submission_spec=plan.submission_spec,
        stage_previews=plan_stage_previews(plan),
    )


@pytest.mark.parametrize(
    ("structure", "desired_output", "custom", "memory_gb", "deciding_stage", "memory_class", "reason"),
    [
        # r2SCAN spec PR 5: PBE_STATIC is the Custom PBE static + PBE DOS. For Si2
        # the extrapolated DOS decides (v1.11.0 and PR 4, the lone static: 8 GB,
        # stage 1, "model 3.8 GB x 1.5 (calibrated)").
        (SI_POSCAR, PBE_STATIC, None, 16, 2, "extrapolated", "(extrapolated: dos stages not measured)"),
        # Relaxed Energy and Relaxed structure are the r2SCAN standard from
        # v2.0.0 (r2SCAN spec PR 4): no memory model for PBEsol/r2SCAN, 128 GB
        # fallback, decided by the first job (the PBEsol pre-relax).
        (SI_POSCAR, "relaxed_energy", None, 128, 1, "fallback", "pbesol is not PBE: no memory model, 128 GB fallback"),
        (NIO_POSCAR, "relaxed_energy", None, 128, 1, "fallback", "pbesol is not PBE: no memory model, 128 GB fallback"),
        (BI2SE3_POSCAR, "relaxed_structure", None, 128, 1, "fallback", "pbesol is not PBE: no memory model, 128 GB fallback"),
        # r2SCAN spec PR 5: no new plan has a PBE SOC stage (a Custom PBE static
        # must precede a PBE DOS or band structure, which refuse SOC, and Custom
        # stages get no automatic SOC), so Bi2Se3's PBE static is collinear
        # (v1.11.0 and PR 4: the automatic SOC static, 392 k-points, 224 GB
        # "above the usual 128 GB maximum", now covered by si216).
        (BI2SE3_POSCAR, PBE_STATIC, None, 80, 1, "extrapolated", "wavefunction size above the measured range"),
        # PBEsol phonons (r2SCAN spec section 13): no memory model, the 128 GB fallback,
        # decided by the first stage (section 12's gap, recorded, not fixed). v2.0.0 (PBE):
        # 16 GB, stage 3, "model 8.1 GB x 1.5 (calibrated)"; v1.11.0 (feb3628): 32 GB
        # extrapolated, at the 850 eV probe cutoff.
        (SI_POSCAR, "phonons", None, 128, 1, "fallback", "pbesol is not PBE: no memory model, 128 GB fallback"),
        # fcc Au's PBE static. From PR 5 no new plan has a PBE SOC stage (see
        # Bi2Se3), so this is the collinear Custom static + DOS, decided by the DOS
        # (v1.11.0 and PR 4: the automatic SOC static, 22x22x22 full mesh, 80 GB,
        # "model 24.1 GB x 3 (extrapolated: wavefunction size above the measured range)").
        (AU_POSCAR, PBE_STATIC, None, 16, 2, "extrapolated", "(extrapolated: dos stages not measured)"),
        # Spin always on with the static k-point standard: larger cells than measured.
        # At 680 eV (v1.11.0: 620 eV, model 22.1 GB).
        (SI40_POSCAR, PBE_STATIC, None, 80, 1, "extrapolated", "model 23.5 GB x 3 (extrapolated: k-points x atoms x grid above the measured range)"),
        (SI64_POSCAR, "relaxed_energy", None, 128, 1, "fallback", "pbesol is not PBE: no memory model, 128 GB fallback"),
        (SI216_POSCAR, PBE_STATIC, None, 224, 1, "extrapolated", "more atoms than measured"),
        (SI_POSCAR, None, [_stage("static", "hse06")], 128, 1, "fallback", "hybrid functional: no memory model, 128 GB fallback"),
        # r2SCAN spec PR 7: the PBEsol pre-relaxation's fallback comes first (until then stage 3, the HSE06 static).
        (SI_POSCAR, "electronic_dos", None, 128, 1, "fallback", "pbesol is not PBE: no memory model, 128 GB fallback"),
    ],
    ids=[
        "si-static", "si-relaxed-energy", "nio-relaxed-energy", "bi2se3-relaxed-structure",
        "bi2se3-pbe-static", "si-phonons", "au-pbe-static", "si40", "si64-relaxed-energy",
        "si216", "si-hse06", "si-hse-dos",
    ],
)
def test_automatic_memory_is_the_largest_stage_request(
    structure, desired_output, custom, memory_gb, deciding_stage, memory_class, reason
):
    plan = _plan(structure, desired_output, custom={"stages": custom} if custom else None)
    field = _memory(plan)

    assert plan.execution_resources.memory_gb == memory_gb
    assert plan.submission_spec["resources"]["mem_gb"] == memory_gb
    assert field["source"] == "automatic"
    assert field["value"] == field["recommended"] == memory_gb
    assert field["deciding_stage"] == deciding_stage
    assert field["class"] == memory_class
    assert field["basis"].startswith(f"{memory_gb} GB: stage {deciding_stage}, ")
    assert reason in field["basis"]
    # CPUs and walltime are decided exactly as before.
    assert plan.execution_resources.cpus == auto.AUTOMATIC_CPUS
    assert plan.execution_resources.walltime == _estimate(plan)["walltime"]


@pytest.mark.parametrize(
    ("desired_output", "cpus", "memory_gb"),
    [
        # The PBE static (Relaxed Energy is the r2SCAN standard from v2.0.0,
        # r2SCAN spec PR 4, with the 128 GB fallback at any rank count). From
        # PR 5 it is the Custom PBE static + DOS, whose extrapolated DOS stage
        # decides (v1.11.0 and PR 4, the lone static: 8, 16, 16, 24, 48).
        (PBE_STATIC, 24, 16),
        (PBE_STATIC, 48, 24),
        (PBE_STATIC, 72, 32),
        (PBE_STATIC, 96, 40),
        (PBE_STATIC, 192, 80),
        ("phonons", 48, 128),  # PBEsol fallback (v2.0.0, PBE: 24; v1.11.0: 64, at the 850 eV probe cutoff)
        ("electronic_dos", 48, 128),  # hybrid fallback
    ],
)
def test_more_cpus_raise_the_memory_request(desired_output, cpus, memory_gb):
    plan = _plan(desired_output=desired_output, resources={"cpus": cpus})
    assert plan.execution_resources.cpus == cpus
    assert plan.execution_resources.memory_gb == memory_gb <= auto.AUTOMATIC_MEMORY_GB
    assert _memory(plan)["source"] == "automatic"
    fewer = _plan(desired_output=desired_output)
    assert memory_gb >= fewer.execution_resources.memory_gb


def test_pbesol_stages_are_sized_as_the_r2scan_standard_is():
    # r2SCAN spec section 12 (recorded, not fixed here): PBEsol has no measured memory
    # model, so a PBEsol phonon or Custom plan gets the 128 GB fallback, or 1.5 x the PBE
    # model for the same cell when that is larger, as the r2SCAN standard does.
    custom = _plan(custom={"stages": [_stage("static", "pbesol", ["spin_polarized"]),
                                      _stage("dos", "pbesol", ["spin_polarized"])]})
    for plan in (custom, _plan(desired_output="phonons")):
        field = _memory(plan)
        assert plan.execution_resources.memory_gb == 128
        assert (field["class"], field["deciding_stage"]) == ("fallback", 1)
        assert "pbesol is not PBE: no memory model, 128 GB fallback" in field["basis"]


def test_r2scan_memory_never_falls_below_the_pbe_model_for_the_same_cell():
    # Policy 4: the 128 GB fallback of a PBEsol/r2SCAN stage goes above 128 GB
    # when the PBE model for the same cell, with its 1.5x margin, needs more.
    base = _estimate(_plan())["stages"][0]
    small = {**base, "theory": "r2scan", "descriptors": {**base["descriptors"], "meta_gga": True}}
    assert auto.stage_memory(small)["memory_gb"] == auto.AUTOMATIC_MEMORY_GB
    large = {**small, "descriptors": {**small["descriptors"], "kpoints": 9261 * 5}}
    need = auto.memory_envelope_gb(large["descriptors"], cpus=auto.AUTOMATIC_CPUS) * auto.MEMORY_SAFETY_MARGIN
    record = auto.stage_memory(large)
    assert need > auto.AUTOMATIC_MEMORY_GB
    assert record["class"] == "fallback"
    assert record["memory_gb"] >= need
    assert "the PBE model for this cell needs" in record["reason"]
    hybrid = {**large, "descriptors": {**large["descriptors"], "hybrid": True}}
    assert auto.stage_memory(hybrid)["memory_gb"] == auto.AUTOMATIC_MEMORY_GB  # unchanged


def test_memory_requests_combine_stages_and_fall_back_to_128_gb():
    base = _estimate(_plan())["stages"][0]
    assert auto.stage_memory(base)["memory_gb"] == 8
    # The Au V5 SOC static's descriptors (fcc, 9261 k-points): inside the measured range.
    au = {
        **base,
        "index": 2,
        "descriptors": {
            **base["descriptors"],
            "atoms": 1,
            "bands": 24,
            "kpoints": 9261,
            "fft_grid": [24, 24, 24],
            "spin_polarized": False,
            "soc": True,
        },
    }
    record = auto.stage_memory(au)
    assert (record["class"], record["memory_gb"], record["factor"]) == ("calibrated", 40, 1.5)
    combined = auto.estimate_memory([base, au])
    assert (combined["memory_gb"], combined["deciding_stage"], combined["stage_memory_gb"]) == (40, 2, [8, 40])
    # More k-points than measured: extrapolated, three times the model.
    beyond = {**au, "descriptors": {**au["descriptors"], "kpoints": 20000}}
    assert auto.stage_memory(beyond)["class"] == "extrapolated"
    assert auto.stage_memory(beyond)["factor"] == 3.0
    # Anything that cannot be sized, or is not PBE, keeps the 128 GB fallback.
    meta_gga = {**base, "descriptors": {**base["descriptors"], "meta_gga": True}}
    hybrid = {**base, "descriptors": {**base["descriptors"], "hybrid": True}}
    for stage in ({"index": 1, "stage_type": "static", "theory": "pbe"}, meta_gga, hybrid, {**base, "theory": "r2scan"}):
        assert auto.stage_memory(stage)["memory_gb"] == 128
        assert auto.stage_memory(stage)["class"] == "fallback"
    assert auto.estimate_memory([])["memory_gb"] == 128


def test_memory_request_ladder_and_the_128_gb_maximum():
    assert auto.memory_request_gb(3.0, model_need=3.0) == (8, None)
    assert auto.memory_request_gb(32.1, model_need=32.1) == (40, None)
    assert auto.memory_request_gb(128.0, model_need=128.0) == (128, None)
    # The extrapolation factor alone never goes above 128 GB.
    value, note = auto.memory_request_gb(200.0, model_need=100.0)
    assert value == 128 and "maximum" in note
    # The model itself needs more: above 128 GB, up to 512 GB.
    value, note = auto.memory_request_gb(400.0, model_need=207.0)
    assert value == 224 and "because the model needs it" in note
    value, note = auto.memory_request_gb(2000.0, model_need=900.0)
    assert value == 512 and "review" in note
    # Every automatic value is one a user can also choose.
    assert set(auto.MEMORY_LADDER_GB) | set(auto.MEMORY_ABOVE_MAXIMUM_GB) <= set(ALLOWED_MEMORY_GB)


@pytest.mark.parametrize(
    "resources",
    [{"memory_gb": 96}, {"memory_gb": "128"}, {"memory_gb": 32, "cpus": 192}, {"memory_gb": 512, "cpus": 48}],
)
def test_manual_memory_is_kept_exactly(resources):
    plan = _plan(desired_output="phonons", resources=resources)
    automatic = _plan(desired_output="phonons", resources={"cpus": resources.get("cpus", 24)})

    assert plan.execution_resources.memory_gb == int(resources["memory_gb"])
    assert _memory(plan)["source"] == "manual"
    assert _memory(plan)["basis"] == "set manually"
    # The automatic recommendation is recorded beside the manual value.
    assert _memory(plan)["recommended"] == automatic.execution_resources.memory_gb


def test_browser_and_machine_api_resolve_the_same_escalated_memory():
    ui = _build(cpus="48")
    api = _plan(resources={"cpus": 48})
    assert ui["submission_spec"]["resources"] == api.submission_spec["resources"]
    # r2SCAN spec PR 5: the Custom PBE static + DOS at 48 ranks (v1.11.0 and PR 4: 16 GB).
    assert ui["submission_spec"]["resources"]["mem_gb"] == 24
    assert ui["submission_spec"]["flow_spec"]["resource_selection"] == _selection(api)
    assert ui["selected_resources"]["automatic_memory_gb"] == 24


def test_memory_policy_change_is_a_new_plan_identity():
    automatic = _plan()
    policy_1_request = _plan(resources={"memory_gb": 128})  # what policy 1 requested automatically
    # r2SCAN spec PR 5: the Custom PBE static + DOS recommends 16 GB, decided by
    # the extrapolated DOS (v1.11.0 and PR 4: 8 GB, calibrated).
    manual_same_value = _plan(resources={"memory_gb": 16})

    # Version 4 (r2SCAN spec PR 4): KSPACING meshes; v1.11.0 reproduces version 3.
    assert auto.POLICY_VERSION == 4
    assert policy_versions()["automatic_resources"]["version"] == 4
    assert _digest(automatic) == _digest(_plan())
    assert len({_digest(automatic), _digest(policy_1_request), _digest(manual_same_value)}) == 3
    assert auto.selection_digest_material(_selection(automatic))["recommended_memory_gb"] == 16
    assert auto.selection_digest_material(_selection(automatic))["memory_class"] == "extrapolated"
    assert automatic.execution_resources.memory_gb == manual_same_value.execution_resources.memory_gb


def test_a_page_planned_under_policy_2_cannot_prepare_with_new_memory(monkeypatch):
    built = _build()
    token = built["selected_resources"]["planned_token"]
    # r2SCAN spec PR 5: the Custom PBE static + DOS's 16 GB (v1.11.0 and PR 4: 8 GB).
    assert "memory_gb=16:automatic" in token and token.endswith(f"/{auto.POLICY_VERSION}")
    # The token a policy-2 page carries: the 32 GB bracket under policy version 2.
    stale = token.replace("memory_gb=16:", "memory_gb=32:").replace(
        f"{auto.POLICY_ID}/{auto.POLICY_VERSION}", f"{auto.POLICY_ID}/2"
    )
    identity = built["submission_spec"]["submission"]
    monkeypatch.setattr(main, "prepare_remote_submission", lambda *a, **k: pytest.fail("prepared"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        response = main.prepare_remote(
            _request("/prepare-remote"),
            structure=SI_POSCAR,
            fmt="poscar",
            purpose=None,
            theory=None,
            modifiers=None,
            cpus="",
            memory_gb="",
            walltime="",
            queue=None,
            created_at=None,
            submission_attempt_id=identity["attempt_id"],
            submission_identity_token=identity["identity_token"],
            workflow_spec_json=None,
            workflow="energy_only",
            method=None,
            planned_resources=stale,
        )
    assert response.status_code == 400
    assert response.context["calculation_error"]["diagnostic"]["code"] == "planned_resources_changed"


# ------------------------------------------------------------ SLURM


def test_generated_slurm_submission_includes_the_qos(plans):
    spec = plans["si2_phonons"].submission_spec
    assert spec["cluster"]["qos"] == "owner100d"
    assert spec["cluster"]["account"] == DEFAULT_ACCOUNT
    assert spec["cluster"]["partition"] == DEFAULT_PARTITION
    script = build_sbatch_script(spec)
    assert "#SBATCH --qos=owner100d\n" in script
    assert f"#SBATCH --time={spec['resources']['walltime']}\n" in script
    command = build_submission_command(spec)
    # PBEsol phonons: 128 GB fallback (r2SCAN spec section 13; v2.0.0: 16G;
    # v1.11.0: 32G, probe cutoff 850 eV).
    assert f"sbatch -p {DEFAULT_PARTITION} -A {DEFAULT_ACCOUNT} --qos=owner100d -N 1 -n 24 --mem=128G -t {spec['resources']['walltime']} --parsable" in command
    assert "#SBATCH --mem=128G\n" in script
    assert "#SBATCH --qos=owner100d" in build_standalone_slurm_example(spec)["text"]


def test_batch_submission_request_carries_the_qos(plans):
    from backend.paramiko_remote import _batch_request_from_submission_spec

    request = _batch_request_from_submission_spec(plans["si2_static"].submission_spec)
    assert request.qos == "owner100d"
    assert BatchSubmissionRequest(
        script_path="/x", partition="p", account="a", nodes=1, ntasks=24, mem_gb=128, walltime="01:00:00"
    ).qos is None


def test_qos_is_only_used_with_the_authorised_account():
    flow_spec = {
        "workflow_spec": main.desired_output_workflow_spec("energy_only").to_dict(),
        "potcar_functional": "PBE_64",
    }
    structure = Structure.from_str(SI_POSCAR, fmt="poscar")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other = create_submission_spec(flow_spec, structure=structure, account="another-account", timestamp="20261016-120000")
        default = create_submission_spec(flow_spec, structure=structure, timestamp="20261016-120000")
    assert other["cluster"]["qos"] is None
    assert "--qos" not in build_sbatch_script(other)
    assert default["cluster"]["qos"] == DEFAULT_QOS


def test_no_submission_restrictions_are_introduced():
    # Any walltime up to the QOS limit, and every allowed CPU and memory value,
    # remain valid explicit requests.
    plan = _plan(resources={"cpus": 192, "memory_gb": 512, "walltime": "2400:00:00"})
    assert plan.execution_resources.walltime == "2400:00:00"
    assert "#SBATCH --time=2400:00:00" in build_sbatch_script(plan.submission_spec)
