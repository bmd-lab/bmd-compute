"""Automatic resources policy 3 against its committed calibration data.

``reference/resource_calibration/measurements.csv`` is the data table and
``fit_envelope.py`` the fit; these tests tie the policy's constants to them,
so a change to either is visible. Planning only: nothing contacts POWER.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import warnings
from pathlib import Path

import pytest

import main
from backend.calculations import automatic_resources as auto
from test_automatic_resources import PBE_STATIC, SI40_POSCAR, SI_POSCAR, _build, _pbe_static, _request

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "reference" / "resource_calibration"


@pytest.fixture(scope="module")
def fit():
    spec = importlib.util.spec_from_file_location("fit_envelope", CALIBRATION / "fit_envelope.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rows(fit):
    return fit.rows()


def test_the_fit_reproduces_the_policy_memory_coefficients(fit, rows):
    _, a, b = fit.fit(fit.memory_jobs(rows))
    assert fit.ceil2(a) == pytest.approx(auto.MEMORY_WAVEFUNCTION_GB)
    assert fit.ceil2(b) == pytest.approx(auto.MEMORY_PROJECTOR_GB)
    assert fit.PER_RANK_GB == auto.MEMORY_PER_RANK_GB


def test_every_measured_pbe_job_is_under_the_envelope_and_requested_with_margin(fit, rows):
    jobs = fit.memory_jobs(rows)
    assert len(jobs) == 32
    for job in jobs:
        name, ranks, measured, terms, _ = job
        envelope = fit.predicted(job, auto.MEMORY_WAVEFUNCTION_GB, auto.MEMORY_PROJECTOR_GB)
        assert envelope >= measured - 1e-9, name
        requested, _ = auto.memory_request_gb(
            (envelope + auto.MEMORY_RUNNER_GB) * auto.MEMORY_SAFETY_MARGIN,
            model_need=(envelope + auto.MEMORY_RUNNER_GB) * auto.MEMORY_SAFETY_MARGIN,
        )
        assert requested >= 1.5 * measured, name


def test_the_au_v5_soc_statics_are_requested_at_1_5_to_3_times_their_peak(fit, rows):
    au = [row for row in rows if row["source"] == "au_v5_2026-12"]
    assert {row["job_id"] for row in au} == {"24176016_2", "24176016_3", "24415707_0"}
    for row in au:
        descriptors = {
            "atoms": int(row["atoms"]),
            "bands": int(row["bands"]),
            "kpoints": int(row["kpoints"]),
            "fft_grid": [int(value) for value in row["fft_grid"].split("x")],
            "spin_polarized": False,
            "soc": True,
        }
        envelope = auto.memory_envelope_gb(descriptors, cpus=24)
        requested, _ = auto.memory_request_gb(envelope * 1.5, model_need=envelope * 1.5)
        assert 1.5 <= requested / float(row["job_peak_memory_gb"]) <= 3.0, row["job_id"]


def test_the_per_step_walltime_envelope_covers_every_completed_pbe_stage(fit, rows):
    checked = 0
    for row in rows:
        if row["theory"] != "pbe" or not row["mean_scf_step_s"] or row["stage_status"] != "complete":
            continue
        bound = auto.pbe_step_upper_seconds(fit.descriptor(row))
        assert float(row["mean_scf_step_s"]) <= bound, row["job_id"]
        checked += 1
    assert checked >= 50


def test_the_calibrated_domain_is_the_measured_range(fit, rows):
    pbe = [row for row in rows if row["theory"] == "pbe" and row["stage_status"] == "complete"]
    assert max(int(row["kpoints"]) for row in pbe) == auto.CALIBRATED_MAX_KPOINTS == 9261
    assert max(int(row["atoms"]) for row in pbe) == auto.CALIBRATED_MAX_ATOMS
    assert max(int(row["bands"]) for row in pbe) == auto.CALIBRATED_MAX_BANDS
    # Measured D (VASP's band count) up to 8.3e10; the estimator's own D for the
    # Au fcc SOC static (24 bands) is 8.45e10, inside the 8.5e10 limit.
    assert max(fit.descriptor(row) for row in pbe) <= auto.CALIBRATED_MAX_DESCRIPTOR
    au_fcc_estimator = 9261 * 24 * 24**3 * math.log2(24**3) * 2
    assert au_fcc_estimator <= auto.CALIBRATED_MAX_DESCRIPTOR
    assert max(fit.wavefunction_term(row) for row in pbe) <= auto.MEMORY_CALIBRATED_MAX_WAVEFUNCTION
    assert max(fit.projector_term(row) for row in pbe) <= auto.MEMORY_CALIBRATED_MAX_PROJECTOR
    assert 9261 * 24 * 24**3 * 2 <= auto.MEMORY_CALIBRATED_MAX_WAVEFUNCTION


def test_the_public_table_names_only_reference_systems(rows):
    allowed = {"Si", "MgO", "NiO", "Au", "Bi2Se3", "magnetic metal", "magnetic oxide", "semiconductor", "oxide", "other"}
    assert {row["system"] for row in rows} <= allowed
    text = (CALIBRATION / "measurements.csv").read_text(encoding="utf-8")
    assert "Sn" not in text
    assert "/bmd" not in text


@pytest.fixture
def admit_pbe(monkeypatch):
    """Admit the PBE chain the calibration covers (retired for new calculations).

    r2SCAN spec section 13 (v3.0.0): the calibration is PBE's, and PBE is
    retired, so no new plan reaches a calibrated stage; the page's coverage
    marking is tested on the PBE chain, admitted here only.
    """

    from backend.calculations import admission

    monkeypatch.setattr(admission, "require_current_theories", lambda workflow: workflow)


@pytest.mark.usefixtures("admit_pbe")
@pytest.mark.parametrize(
    ("structure", "workflow", "memory_gb", "coverage"),
    [
        # The PBE calibration covers PBE stages. BMD standard 3 made energy_only
        # the r2SCAN static and r2SCAN spec PR 5 the phase-diagram static, so the
        # PBE static is the Custom PBE static + PBE DOS, whose DOS stage is
        # extrapolated (v1.11.0: energy_only; PR 4: phase_diagram_static, then
        # Si was "calibrated"). The calibrated page is now the phonons with
        # memory set by hand (manual fields do not count; under the tests'
        # synthetic cutoff the automatic phonon memory is extrapolated).
        # r2SCAN spec section 13: the phonons are PBEsol, not calibrated, so
        # no Desired Output page is calibrated any more (v2.0.0: "calibrated").
        (SI_POSCAR, "phonons", "64", "extrapolated"),
        (SI_POSCAR, PBE_STATIC, "", "extrapolated"),
        (SI40_POSCAR, PBE_STATIC, "", "extrapolated"),
        (SI_POSCAR, "electronic_dos", "", "fallback"),
        # The r2SCAN static has no memory model: 128 GB fallback (automatic
        # resources 4; v1.11.0: energy_only was the calibrated PBE static).
        (SI_POSCAR, "energy_only", "", "fallback"),
    ],
)
def test_the_page_marks_how_far_the_resources_rest_on_measurements(structure, workflow, memory_gb, coverage):
    context = _build(structure=structure, workflow=workflow, memory_gb=memory_gb)
    assert context["selected_resources"]["coverage"] == coverage


@pytest.mark.usefixtures("admit_pbe")
def test_the_coverage_line_is_rendered_for_automatic_resources():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        response = main.build_workflow(
            _request("/build-workflow"),
            structure=SI40_POSCAR,
            fmt="poscar",
            purpose=None,
            theory=None,
            modifiers=None,
            cpus="",
            memory_gb="",
            walltime="",
            queue=None,
            # The PBE static: a Custom PBE static + PBE DOS from r2SCAN spec PR 5
            # (v1.11.0: energy_only; PR 4: phase_diagram_static, both now r2SCAN).
            workflow_spec_json=json.dumps(_pbe_static()),
            workflow=None,
            method=None,
        )
    html = response.body.decode()
    line = re.search(r'data-resource-coverage="extrapolated">(.*?)</div>', html, re.S)
    assert line, "coverage line missing"
    assert "Extrapolated" in line.group(1)
    assert "Memory 80 GB: stage 1, model" in line.group(1)
    assert re.search(r'data-hardware-value="memory_gb">80 GB<', html)
