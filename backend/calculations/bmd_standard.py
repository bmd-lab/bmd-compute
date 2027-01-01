"""The BMD standard: one declared, versioned record of BMD Compute's DFT settings.

``BMD_STANDARD_VERSION`` identifies the whole set of numbers and rules that
decide a BMD calculation's generated inputs. Every plan records it
(``standard_record``) beside the existing sub-rule ids, which keep their own
versions so records written before this module stay readable without any
backfill. A change to any number or rule owned here bumps the version.

From version 3 (r2SCAN spec PR 4, decided by Lee Burton on 27 Dec 2026, "Yes,
switch over") the standard's geometry and energy are atomate2 0.1.5's
``MP24DoubleRelaxStaticMaker`` on pymatgen's ``MP24RelaxSet`` /
``MP24StaticSet``, unmodified: a PBEsol pre-relax, an r2SCAN relax and an
r2SCAN static, at MP24's ENCUT of 680 eV and ``KSPACING`` from the previous
job's band gap (``backend.calculations.r2scan_standard``). No +U and no
dispersion correction. The version is recorded for provenance only.
Declared exceptions, which keep their own semi-local (PBEsol) or HSE06
settings apart from section 1: phonons (wholly PBEsol, on the MP24 POTCARs,
``_h`` lanthanide compounds refused); the HSE06 electronic structure (HSE06
settings on the r2SCAN standard's geometry and POTCARs, r2SCAN spec PR 7;
v1.11.0 ran it on a PBE geometry); Custom PBEsol DOS and band structure and
their PBEsol precursors; the structure search's screening steps 1-2
(separately versioned). Section 2 below governs only those semi-local stages.
PBEsol replaced PBE in the exceptions with the PBEsol amendment (r2SCAN spec
section 13, signed by Lee Burton 1 Jan 2027); v2.0.0 ran them in PBE.

This module owns three things:

1. **Common settings** (``bmd_compute.common_vasp_settings``, decided by Lee
   Burton on 28 Dec 2026: "i want the vasp settings to be consistent across
   all bmd functions"): every stage BMD writes runs at ENCUT 680 eV,
   ENAUG 1360 eV and LORBIT 11, MP24's values (``COMMON_INCAR``). The r2SCAN
   standard's jobs carry them from MP24's own sets; every other stage gets
   them from ``vasp_stage_definitions.apply_common_incar_settings`` and the
   phonon force generator. The only stages without them are the structure
   search's screening steps 1-2 (USPEX manual INCARs, signed 27 Dec 2026,
   ``backend.structure_search.incar_policy``). This rule replaces v1.11.0's
   ``bmd_compute.static_energy_cutoff/1`` (``max(620 eV, ...)``) and
   ``bmd_compute.plane_wave_cutoff/1`` (``ceil(1.3 x max ENMAX / 50) x 50``).
2. **Static Energy smearing** (``bmd_compute.static_smearing``): the
   tetrahedron method with Bloechl corrections (ISMEAR = -5; P. E. Bloechl,
   O. Jepsen and O. K. Andersen, Phys. Rev. B 49, 16223 (1994); lab decision
   of 16 Dec 2026, ``docs/methodology.md`` section 4). The tetrahedron method
   needs at least 4 k-points. For a smaller mesh (a molecule or slab in a
   large box, or the Gamma-only modifier) BMD itself sets ISMEAR = 0 and keeps
   the stage's SIGMA (0.05 eV for the Static Energy): the same values pymatgen
   used to substitute silently, now a declared, recorded BMD rule. The same
   rule as the semi-local band structure's explicit ISMEAR = 0 (``hse_band_sigma`` and
   ``test_smearing_consistency``). Version 2 (25 Dec 2026) applies it also to
   the semi-local Density of States, which restarts from the static with its
   smearing (``backend.calculations.dos_smearing``); generated inputs are
   unchanged, only who sets them.
3. **Inherited defaults**: values that BMD's generated inputs take from
   atomate2 / pymatgen versions pinned in
   ``constraints/scientific-runtime.txt`` (``UPSTREAM``) without BMD writing them. They are
   declared here with their source so an upstream change is caught by
   ``tests/test_bmd_standard.py`` instead of changing calculations silently.
   Declaring them changes no generated input.

Separately versioned (not part of the standard, as decided on 19 Dec 2026):
the structure-search INCAR policy (ladder steps 1-3 and parallel tags), the
structure-search admission and finalist selection policies (product rules,
not DFT settings) and the phonon workflow (displacement and supercell
policy).
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

BMD_STANDARD_ID = "bmd_compute.bmd_standard"
# Version 1: the first declared standard (D5 static cutoff, D7 explicit
# tetrahedron rule, D8 declared inherited defaults).
# Version 2: the explicit small-mesh smearing rule also set by BMD for the PBE
# Density of States (static_smearing/2); no generated input changes.
# Version 3 (r2SCAN spec PR 4, 27 Dec 2026): the r2SCAN standard (atomate2
# MP24 makers, unmodified; MP24 POTCARs; no +U, no dispersion), with the
# declared PBE exceptions, and the common settings of section 1 (28 Dec 2026)
# on every stage. Version 3 is first released in v2.0.0, so the common
# settings join it rather than make a version 4. v1.11.0 reproduces version 2.
# Still version 3 after the PBEsol amendment (r2SCAN spec section 13, decision
# A3): the r2SCAN standard is unchanged; its declared exceptions move from PBE
# to PBEsol, recorded by their own versions (phonon workflow 4, method
# considerations 10) and by each stage's theory.
BMD_STANDARD_VERSION = 3

# --------------------------------------------------------------------------
# 1. Common settings
# --------------------------------------------------------------------------

COMMON_SETTINGS_RULE_ID = "bmd_compute.common_vasp_settings"
COMMON_SETTINGS_RULE_VERSION = 1
# MP24's values (pymatgen MP24RelaxSet.yaml), on every stage BMD writes.
COMMON_INCAR: Mapping[str, Any] = {"ENCUT": 680, "ENAUG": 1360, "LORBIT": 11}

COMMON_SETTINGS_DECISION = {
    "topic": "VASP settings consistent across BMD functions",
    "date": "2026-12-28",
    "decided_by": "Lee Burton",
    "rule": "i want the vasp settings to be consistent across all bmd functions",
    "applied_as": (
        "ENCUT 680 eV, ENAUG 1360 eV and LORBIT 11 on every stage; other differences "
        "only as signed exceptions"
    ),
}

# --------------------------------------------------------------------------
# 2. Static Energy smearing
# --------------------------------------------------------------------------

STATIC_SMEARING_RULE_ID = "bmd_compute.static_smearing"
STATIC_SMEARING_RULE_VERSION = 2
STATIC_ISMEAR = -5
STATIC_SIGMA_EV = 0.05
# VASP's tetrahedron method needs at least four k-points (pymatgen's check).
TETRAHEDRON_MINIMUM_KPOINTS = 4
SMALL_MESH_ISMEAR = 0

STATIC_SMEARING_DECISION = {
    "topic": "Static Energy smearing",
    "date": "2026-12-16",
    "decided_by": "Lee Burton",
    "rule": "every Static Energy uses the tetrahedron method (ISMEAR = -5)",
    "reference": "P. E. Bloechl, O. Jepsen and O. K. Andersen, Phys. Rev. B 49, 16223 (1994)",
}

# --------------------------------------------------------------------------
# 3. Inherited defaults (declared, never written by BMD)
# --------------------------------------------------------------------------

# The scientific runtime these values were read from (constraints/scientific-runtime.txt).
UPSTREAM = {"atomate2": "0.1.5", "pymatgen": "2026.5.4"}

INHERITED_DEFAULTS: Mapping[str, Mapping[str, Any]] = {
    "NELM": {
        "value": 200,
        "applies_to": "every BMD stage (INCAR NELM)",
        "source": "pymatgen MPScanRelaxSet.yaml via atomate2 _BASE_VASP_SET",
    },
    "phonon_force_EDIFF": {
        "value": 1e-7,
        "applies_to": "phonon displacement force calculations (INCAR EDIFF)",
        "source": "atomate2 PhononDisplacementMaker default user_incar_settings",
    },
    "relaxation_reciprocal_density": {
        "value": 64,
        "applies_to": "Geometry Optimisation k-points (pymatgen reciprocal density)",
        "source": "atomate2 _BASE_VASP_SET KPOINTS update (RelaxSetGenerator)",
    },
    "pbe_dos_reciprocal_density": {
        "value": 100,
        # The key name is stored in records, so it keeps "pbe"; the stage is
        # PBEsol since r2SCAN spec section 13.2.
        "applies_to": "semi-local (PBEsol) Density of States k-points (uniform mode, pymatgen reciprocal density)",
        "source": "atomate2 NonSCFSetGenerator.reciprocal_density",
    },
    # The r2SCAN standard (version 3): every value of MP24's sets is inherited;
    # these are the ones the reader needs, declared so an upstream change is
    # caught (the golden file pins the rest).
    "mp24_encut_ev": {
        "value": 680,
        "applies_to": "every job of the r2SCAN standard (INCAR ENCUT)",
        "source": "pymatgen MP24RelaxSet.yaml via MP24RelaxSet / MP24StaticSet",
    },
    "mp24_kspacing_without_gap": {
        "value": 0.22,
        "applies_to": (
            "r2SCAN standard job without a previous band gap, or with a metallic one "
            "(INCAR KSPACING, 1/Angstrom)"
        ),
        "source": "pymatgen MP24RelaxSet.yaml KSPACING; auto_kspacing for a gap below bandgap_tol",
    },
    "mp24_relax_EDIFFG": {
        "value": -0.02,
        "applies_to": "r2SCAN standard relaxations (INCAR EDIFFG, eV/Angstrom)",
        "source": "pymatgen MP24RelaxSet.yaml",
    },
}


def inherited_default(name: str) -> Any:
    """The declared value of an inherited default."""

    return deepcopy(INHERITED_DEFAULTS[name]["value"])


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------


def static_smearing_for_mesh(
    requested_ismear: Any,
    kpoint_count: int | None,
) -> dict[str, Any]:
    """INCAR smearing updates the static smearing rule makes for a mesh.

    Returns ``{}`` unless the stage requests the tetrahedron method on a mesh
    with fewer than ``TETRAHEDRON_MINIMUM_KPOINTS`` k-points, in which case it
    returns ``{"ISMEAR": 0}`` (SIGMA stays as the stage sets it).
    """

    if kpoint_count is None or requested_ismear != STATIC_ISMEAR:
        return {}
    if kpoint_count < TETRAHEDRON_MINIMUM_KPOINTS:
        return {"ISMEAR": SMALL_MESH_ISMEAR}
    return {}


def kpoint_count(kpoints: Any) -> int | None:
    """Number of k-points of an automatic or explicit KPOINTS object, if known."""

    if kpoints is None:
        return None
    try:
        kpts = list(kpoints.kpts)
    except Exception:
        return None
    style = str(getattr(kpoints, "style", "")).lower()
    if any(name in style for name in ("gamma", "monkhorst")) and len(kpts) == 1:
        count = 1
        for value in kpts[0]:
            count *= int(value)
        return count
    if "automatic" in style:
        return None
    return len(kpts)


def common_settings_record() -> dict[str, Any]:
    return {
        "id": COMMON_SETTINGS_RULE_ID,
        "version": COMMON_SETTINGS_RULE_VERSION,
        "incar": dict(COMMON_INCAR),
        "applies_to": "every stage BMD writes, except the structure search's screening steps 1-2",
        "lab_decision": dict(COMMON_SETTINGS_DECISION),
    }


def static_smearing_record() -> dict[str, Any]:
    return {
        "id": STATIC_SMEARING_RULE_ID,
        "version": STATIC_SMEARING_RULE_VERSION,
        "ISMEAR": STATIC_ISMEAR,
        "SIGMA": STATIC_SIGMA_EV,
        "minimum_kpoints": TETRAHEDRON_MINIMUM_KPOINTS,
        "below_minimum": {
            "ISMEAR": SMALL_MESH_ISMEAR,
            "SIGMA": "unchanged (the stage's own SIGMA)",
            "set_by": (
                "BMD (backend.calculations.static_kpoints.BmdStaticSetGenerator and "
                "backend.calculations.dos_smearing.BmdDosSetGenerator), not pymatgen"
            ),
        },
        "applies_to": (
            "every semilocal (PBE-family) Static Energy, final and preparatory, and the "
            "semi-local Density of States, which keeps the preceding static's smearing"
        ),
        "lab_decision": dict(STATIC_SMEARING_DECISION),
    }


# ``backend.calculations.method_considerations.POLICY_VERSION``, repeated here
# because that module imports pymatgen and the standard is also described by
# the dependency-free capability producer. tests/test_bmd_standard.py keeps
# the two equal.
METHOD_CONSIDERATIONS_POLICY_VERSION = 10


def sub_rules() -> dict[str, dict[str, Any]]:
    """The existing rule and policy ids that make up this standard version."""

    from backend.calculations import (
        custodian_policy,
        dft_u_policy,
        geometry_relaxation,
        hse_band_sigma,
        phase_diagram_recipe,
        r2scan_standard,
        static_kpoints,
    )

    return {
        "r2scan_standard": {"id": r2scan_standard.PROTOCOL_ID, "version": r2scan_standard.PROTOCOL_VERSION},
        "common_vasp_settings": {"id": COMMON_SETTINGS_RULE_ID, "version": COMMON_SETTINGS_RULE_VERSION},
        "static_smearing": {"id": STATIC_SMEARING_RULE_ID, "version": STATIC_SMEARING_RULE_VERSION},
        "geometry_relaxation": {
            "id": geometry_relaxation.PROTOCOL_ID,
            "version": geometry_relaxation.PROTOCOL_VERSION,
        },
        "static_kpoints": {
            "id": static_kpoints.STATIC_KPOINT_RULE_ID,
            "version": static_kpoints.STATIC_KPOINT_RULE_VERSION,
        },
        "method_considerations": {"version": METHOD_CONSIDERATIONS_POLICY_VERSION},
        "dft_u": {"id": dft_u_policy.POLICY_ID, "version": dft_u_policy.POLICY_VERSION},
        "hse_band_sigma": {"id": hse_band_sigma.POLICY_ID, "version": hse_band_sigma.POLICY_VERSION},
        "custodian": {
            "id": custodian_policy.BMD_CUSTODIAN_POLICY_ID,
            "version": custodian_policy.BMD_CUSTODIAN_POLICY_VERSION,
        },
        "phase_diagram_static": {
            "id": phase_diagram_recipe.POLICY_ID,
            "version": phase_diagram_recipe.POLICY_VERSION,
        },
    }


SEPARATELY_VERSIONED = {
    "structure_search_incar": "backend.structure_search.incar_policy.INCAR_POLICY_VERSION",
    "structure_search_admission": "backend.structure_search.admission.ADMISSION_POLICY_VERSION",
    "structure_search_finalist_selection": "backend.structure_search.finalists.SELECTION_POLICY_VERSION",
    "phonon_workflow": "backend.phonons.workflow.PHONON_WORKFLOW_VERSION",
}


def standard_record() -> dict[str, Any]:
    """The record every plan carries: the version and its sub-rules."""

    return {
        "id": BMD_STANDARD_ID,
        "version": BMD_STANDARD_VERSION,
        "sub_rules": sub_rules(),
        "inherited_defaults": {
            "upstream": dict(UPSTREAM),
            "values": {name: entry["value"] for name, entry in INHERITED_DEFAULTS.items()},
        },
        "separately_versioned": sorted(SEPARATELY_VERSIONED),
    }


DECLARED_EXCEPTIONS = {
    "phonons": (
        "wholly PBEsol (relaxation and forces; phonon workflow 4) on the MP24 POTCARs; _h lanthanide "
        "compounds refused; spec sections 3 and 13.1"
    ),
    "hse06_electronic_structure": (
        "HSE06 DOS and band structure (\"HSE06 unchanged\", spec section 3) on the r2SCAN standard's "
        "geometry and MP24 POTCARs"
    ),
    # The key keeps its v2.0.0 name; the chains are PBEsol since spec section 13.2.
    "custom_pbe_dos_band": (
        "Custom PBEsol DOS and band structure and their PBEsol precursors, on the MP24 POTCARs "
        "(decision D1; spec section 13.2)"
    ),
    "structure_search_screening": (
        "search ladder steps 1-2: the USPEX manual's INCARs and early cutoff (6 Nov 2026, Q-D1), "
        "separately versioned (structure_search_incar)"
    ),
}


def r2scan_standard_record() -> dict[str, Any]:
    """What version 3 adopts, for the reader (spec sections 2.3, 4.1, 4.2, 4.5)."""

    from backend.calculations import custodian_policy, r2scan_standard

    return {
        "id": r2scan_standard.PROTOCOL_ID,
        "version": r2scan_standard.PROTOCOL_VERSION,
        "workflow": "atomate2.vasp.flows.mp.MP24DoubleRelaxStaticMaker",
        "makers": dict(r2scan_standard.ATOMATE2_MAKERS),
        "modified": False,
        "bmd_sets_only": ["job name", "Custodian handlers", "NCORE", "ISPIN (spin rule)", "SOC tags (SOC rule)"],
        "encut_ev": r2scan_standard.ENCUT_EV,
        "kspacing": "auto_kspacing from the previous job's band gap; 0.22 without one",
        "dft_u": "none",
        "dispersion": "none (stated limitation)",
        "custodian": {
            "id": custodian_policy.BMD_CUSTODIAN_POLICY_ID,
            "version": custodian_policy.BMD_CUSTODIAN_POLICY_VERSION,
        },
        "declared_exceptions": dict(DECLARED_EXCEPTIONS),
    }


def standard_payload() -> dict[str, Any]:
    """The full description: the record plus the rules it owns."""

    return {
        **standard_record(),
        "r2scan_standard": r2scan_standard_record(),
        "common_vasp_settings": common_settings_record(),
        "static_smearing": static_smearing_record(),
        "inherited_defaults": {
            "upstream": dict(UPSTREAM),
            "values": deepcopy({name: dict(entry) for name, entry in INHERITED_DEFAULTS.items()}),
        },
        "separately_versioned": dict(SEPARATELY_VERSIONED),
    }


__all__ = [
    "BMD_STANDARD_ID",
    "BMD_STANDARD_VERSION",
    "COMMON_INCAR",
    "COMMON_SETTINGS_RULE_ID",
    "COMMON_SETTINGS_RULE_VERSION",
    "DECLARED_EXCEPTIONS",
    "INHERITED_DEFAULTS",
    "SMALL_MESH_ISMEAR",
    "STATIC_ISMEAR",
    "STATIC_SIGMA_EV",
    "STATIC_SMEARING_RULE_ID",
    "STATIC_SMEARING_RULE_VERSION",
    "TETRAHEDRON_MINIMUM_KPOINTS",
    "inherited_default",
    "common_settings_record",
    "kpoint_count",
    "r2scan_standard_record",
    "standard_payload",
    "standard_record",
    "static_smearing_for_mesh",
]
