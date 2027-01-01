"""PBEsol as BMD Compute's single semi-local level of theory (r2SCAN spec section 13,
signed by Lee Burton, 1 Jan 2027: "Signed, accept all").

The text items of section 13.4 that no other test pins: the front-page Phase
diagram card and ``docs/methodology.md``.
"""

from __future__ import annotations

from pathlib import Path

import main
from backend.calculations import admission
from backend.calculations.models import BASE_THEORY, RETIRED_THEORIES, Theory
from backend.phonons import workflow as phonon_workflow

ROOT = Path(__file__).resolve().parents[1]


def test_the_base_theory_is_pbesol_and_pbe_is_retired():
    assert BASE_THEORY is Theory.PBESOL
    assert RETIRED_THEORIES == frozenset({Theory.PBE})
    assert admission.PHONON_THEORY is Theory.PBESOL
    assert admission.ADMISSION_POLICY_VERSION == 2
    # Phonon workflow 4 (v2.0.0: 3, PBE with GGA removed).
    assert phonon_workflow.PHONON_WORKFLOW_VERSION == 4
    assert phonon_workflow.PHONON_FORCE_BMD_INCAR_AMENDMENTS["GGA"] == "PS"


def test_the_front_page_phase_diagram_card_names_the_r2scan_static():
    # Section 12 (v2.0.0 said "one spin-polarised PBE static per phase").
    card = main.front_page_choice(main.PHASE_DIAGRAM_OUTPUT)
    assert "one spin-polarised r2SCAN static per phase" in card["description"]
    assert "PBE" not in card["description"]


def test_methodology_describes_the_exceptions_in_pbesol():
    text = (ROOT / "docs" / "methodology.md").read_text(encoding="utf-8")
    assert ("| Phonons | `phonons` | BMD Standard Geometry Relaxation (PBEsol) -> PBEsol Phonon Force "
            "Calculations") in text
    assert "### PBEsol Density of States and Band Structure (Custom only)" in text
    assert "### PBEsol Static Energy" in text
    assert "| PBEsol Density of States | reciprocal density 100 (adopted) |" in text
    assert "v2.0.0 (tag 73614995) reproduces" in text
