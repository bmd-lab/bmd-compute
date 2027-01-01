"""Publication Methods text for a result an ended BMD Compute job returned.

Built only from execution evidence (``publication_methods.evidence``: the settings VASP executed, the
Phonopy record, recorded package versions) and the result already parsed (geometry convergence), with
citations from the verified registry (``publication_methods.registry``). Deterministic and offline. A
setting that was not recorded is left out of the text and listed in ``notes``; a reference that has
not been verified is shown as pending and left out of the BibTeX.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Iterable

from publication_methods.registry import load_registry, method_applies, method_references, software_guidance

METHODS_SCHEMA = "bmd_compute.methods"
METHODS_SCHEMA_VERSION = 2  # v2: ``subject`` ("calculation" or "structure_search")
MAX_LISTED_AUTHORS = 10

STAGE_NOUNS = {
    "relax": "geometry optimisation",
    "static": "static",
    "dos": "density-of-states",
    "band_structure": "band-structure",
    "phonon_forces": "phonon force",
}
ISIF_DEGREES = {
    2: "ionic positions at fixed cell",
    3: "ionic positions, cell shape and cell volume",
    4: "ionic positions and cell shape at constant volume",
}
IBRION_ALGORITHMS = {1: "a quasi-Newton (RMM-DIIS) algorithm", 2: "the conjugate-gradient algorithm"}
ORBITALS = {0: "s", 1: "p", 2: "d", 3: "f"}
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


class Citations:
    """Numbering by first mention; one number per reference across all stages."""

    def __init__(self, registry: dict):
        self.registry = registry
        self.order: list[str] = []

    def cite(self, keys: Iterable[str]) -> str:
        numbers = []
        for key in keys:
            if key not in self.registry["references"]:
                raise KeyError(key)
            if key not in self.order:
                self.order.append(key)
            numbers.append(self.order.index(key) + 1)
        return f" [{_compress(sorted(set(numbers)))}]" if numbers else ""

    def pending(self) -> list[tuple[int, str]]:
        return [
            (number, key)
            for number, key in enumerate(self.order, start=1)
            if self.registry["references"][key]["status"] != "verified"
        ]


def _compress(numbers: list[int]) -> str:
    groups, start = [], None
    for index, number in enumerate(numbers):
        if start is None:
            start = number
        if index + 1 == len(numbers) or numbers[index + 1] != number + 1:
            groups.append(str(start) if number == start else f"{start}{'–' if number - start > 1 else ', '}{number}")
            start = None
    return ", ".join(groups)


def _number(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return str(value)
    if value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
        exponent = math.floor(math.log10(abs(value)))
        mantissa = value / 10**exponent
        power = f"10{str(exponent).translate(SUPERSCRIPT)}"
        return power if math.isclose(mantissa, 1.0) else f"{mantissa:g} × {power}"
    return f"{value:g}"


def _join(items: list[str]) -> str:
    items = [item for item in items if item]
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _setting(stage: dict, name: str) -> Any:
    vasp = stage.get("vasp") or {}
    incar, parameters = vasp.get("incar") or {}, vasp.get("parameters") or {}
    return incar[name] if name in incar else parameters.get(name)


def _close(value: Any, target: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isclose(value, target, rel_tol=1e-6)


def functional(stage: dict) -> str | None:
    """The exchange-correlation functional VASP executed: ``pbe``, ``pbesol``, ``r2scan``, ``hse06`` or None."""

    if _setting(stage, "LHFCALC") is True:
        if _close(_setting(stage, "HFSCREEN"), 0.2) and _close(_setting(stage, "AEXX"), 0.25):
            return "hse06"
        return None
    metagga = str(_setting(stage, "METAGGA") or "").strip().upper()
    if metagga and metagga not in ("--", "NONE"):
        return "r2scan" if metagga == "R2SCAN" else None
    gga = str(_setting(stage, "GGA") or "--").strip().upper()
    titles = " ".join(p.get("titel", "") for p in (stage.get("vasp") or {}).get("potcars") or [])
    if gga in ("PE", "PBE") or (gga == "--" and "PAW_PBE" in titles):
        return "pbe"
    # PBEsol: the pre-relaxation of the r2SCAN standard (MP24PreRelaxMaker) and, since 1 January 2027,
    # BMD's single semi-local level of theory (phonons, Custom stages; spec section 13).
    if gga == "PS":
        return "pbesol"
    return None


FUNCTIONAL_PHRASES = {
    "pbe": ("the generalised-gradient approximation of Perdew, Burke and Ernzerhof (PBE)", "pbe"),
    "r2scan": ("the r²SCAN meta-generalised-gradient approximation", "r2scan"),
    "pbesol": ("the PBEsol generalised-gradient approximation", "pbesol"),
    "hse06": ("the HSE06 screened hybrid functional (25% exact exchange, screening parameter 0.2 Å⁻¹)", "hse06"),
}
FUNCTIONAL_SHORT = {"pbe": "PBE", "r2scan": "r²SCAN", "pbesol": "PBEsol", "hse06": "HSE06"}


def smearing(stage: dict, citations: Citations, notes: list[str]) -> str | None:
    ismear, sigma = _setting(stage, "ISMEAR"), _setting(stage, "SIGMA")
    if ismear == 0 and sigma is not None:
        return f"Gaussian smearing of {_number(sigma)} eV"
    if ismear == -5:
        return "the tetrahedron method with Blöchl corrections" + citations.cite(method_references("tetrahedron_blochl")["cite"])
    if ismear == -4:
        return "the tetrahedron method without Blöchl corrections"
    if ismear == -1 and sigma is not None:
        return f"Fermi–Dirac smearing of {_number(sigma)} eV"
    if isinstance(ismear, int) and ismear >= 1 and sigma is not None:
        return f"Methfessel–Paxton smearing of order {ismear} and width {_number(sigma)} eV" + _method_cite("methfessel_paxton", citations, notes)
    notes.append(f"The smearing of {stage_name(stage)} was not recorded in its vasprun.xml.")
    return None


def _method_cite(name: str, citations: Citations, notes: list[str]) -> str:
    rule = method_references(name)
    if not rule["cite"] and rule.get("note"):
        notes.append(rule["note"])
    return citations.cite(rule["cite"])


def kpoint_mesh(stage: dict, citations: Citations, notes: list[str]) -> str | None:
    kpoints = (stage.get("vasp") or {}).get("kpoints") or {}
    style = str(kpoints.get("style") or "").lower()
    divisions = kpoints.get("divisions")
    mesh = " × ".join(str(d) for d in divisions) if isinstance(divisions, list) and len(divisions) == 3 else None
    if style.startswith("gamma") and mesh:
        return f"a Γ-centred {mesh} k-point mesh"
    if style.startswith("monkhorst") and mesh:
        return f"a {mesh} Monkhorst–Pack k-point mesh" + _method_cite("monkhorst_pack", citations, notes)
    if kpoints.get("count"):
        return f"an explicit list of {kpoints['count']} k-points"
    return None


def stage_name(stage: dict) -> str:
    return f"stage {stage.get('index')} ({STAGE_NOUNS.get(stage.get('stage_type'), stage.get('stage_type'))})"


def _energy(value: Any) -> str:
    return f"{_number(value)} eV"


# The Materials Project GGA+U set as BMD applies it, read from the one declared copy:
# publication_methods/declared_defaults.json, row ``dft_u_values`` (tests/test_declared_defaults.py pins it,
# and the SHA-256 of the whole pinned MPRelaxSet.yaml, so LDAUL = 2 and LDAUJ = 0 are pinned with it). The
# Materials Project fitted these values with the datasets in ``mprelaxset_potcars``, not with the
# atomate2/PBE_64 datasets BMD uses (r2SCAN spec section 9.2, Lee Burton, 26 Dec 2026). Their source papers
# stay pending (docs/methods-gaps-spec.md gap 3).
DECLARED_DEFAULTS_PATH = Path(__file__).with_name("declared_defaults.json")


def _mp_gga_u() -> tuple[dict[str, float], dict[str, str]]:
    """(U_eff by element, MP POTCAR by element) for elements whose oxide and fluoride values agree."""

    rows = json.loads(DECLARED_DEFAULTS_PATH.read_text(encoding="utf-8"))["defaults"]
    live = next(row for row in rows if row["id"] == "dft_u_values")["live"]
    oxide, fluoride = live["ldauu"]["O"], live["ldauu"]["F"]
    u_eff = {el: float(u) for el, u in oxide.items() if el in fluoride and math.isclose(u, fluoride[el], abs_tol=1e-9)}
    return u_eff, dict(live["mprelaxset_potcars"])


def _mp_u_source(applied: list[tuple[str, str, float]]) -> str | None:
    """Where the U values come from, if every applied U_eff is the Materials Project value on d states.

    ``applied`` holds (element, executed POTCAR symbol, U_eff) for each element with a non-zero U on d states.
    """

    mp_u, mp_potcars = _mp_gga_u()
    if not applied or any(
        element not in mp_u or element not in mp_potcars or not math.isclose(u_eff, mp_u[element], abs_tol=1e-6)
        for element, _symbol, u_eff in applied
    ):
        return None
    mp_sets = _join([mp_potcars[element] for element, _symbol, _u in applied])
    differing = [symbol for element, symbol, _u in applied if symbol and symbol != mp_potcars[element]]
    text = ("the U values are the Materials Project GGA+U values (pymatgen-core MPRelaxSet.yaml), which the "
            f"Materials Project fitted with its own PAW datasets ({mp_sets})")
    if differing:
        text += f", not with the {_join(differing)} dataset{'s' if len(differing) > 1 else ''} used here"
    return text


def _note_pending_cite(rule_name: str, subject: str, notes: list[str]) -> None:
    """Say which reference a rule still waits for; pending entries are never rendered as references."""

    registry = load_registry()
    for key in method_references(rule_name, registry).get("pending_cite") or []:
        notes.append(f"The reference for {subject} ({registry['references'][key]['label']}) is pending "
                     "verification and is not cited.")


def _treatments(stage: dict, citations: Citations, notes: list[str]) -> list[str]:
    """Spin, spin-orbit coupling, DFT+U and dispersion, as executed."""

    parts = []
    if _setting(stage, "LSORBIT") is True:
        parts.append("spin–orbit coupling (non-collinear)" + _method_cite("spin_orbit", citations, notes))
    elif _setting(stage, "ISPIN") == 2:
        parts.append("spin polarisation")
    if _setting(stage, "LDAU") is True:
        ldautype = _setting(stage, "LDAUTYPE")
        potcars = (stage.get("vasp") or {}).get("potcars") or []
        species = [p.get("element") for p in potcars]
        symbols = [(p.get("titel") or "").split()[1] if len((p.get("titel") or "").split()) > 1 else None
                   for p in potcars]
        values = []
        applied = []
        for element, symbol, l_value, u, j in zip(
                species, symbols, *(_setting(stage, n) or [] for n in ("LDAUL", "LDAUU", "LDAUJ"))):
            if isinstance(l_value, int) and l_value >= 0 and not math.isclose(u - j, 0.0, abs_tol=1e-9):
                values.append(f"U_eff = {_number(round(u - j, 6))} eV on {element} {ORBITALS.get(l_value, l_value)}")
                applied.append((element, symbol, round(u - j, 6) if l_value == 2 else float("nan")))
        if ldautype == 2:
            source = _mp_u_source(applied)
            detail = _join(values) + (f"; {source}" if source else "")
            parts.append("the rotationally invariant DFT+U approach of Dudarev et al."
                         + citations.cite(method_references("dft_u_dudarev")["cite"])
                         + (f" ({detail})" if values else ""))
        else:
            notes.append(f"{stage_name(stage)} used DFT+U with LDAUTYPE = {ldautype}, which has no registry entry.")
            parts.append("DFT+U" + (f" ({_join(values)})" if values else ""))
    ivdw = _setting(stage, "IVDW")
    if ivdw in (11, 12):
        rule = "d3_zero" if ivdw == 11 else "d3_bj"
        damping = "zero damping" if ivdw == 11 else "Becke–Johnson damping"
        parts.append(f"the DFT-D3 dispersion correction with {damping}" + citations.cite(method_references(rule)["cite"]))
    elif ivdw not in (None, 0):
        notes.append(f"{stage_name(stage)} used IVDW = {ivdw}, which has no registry entry.")
        parts.append(f"a dispersion correction (IVDW = {ivdw})")
    return parts


def _electronic_settings(stage: dict, citations: Citations, notes: list[str], *, with_cutoff: bool = True) -> list[str]:
    parts = []
    encut = _setting(stage, "ENCUT")
    if with_cutoff and encut is not None:
        parts.append(f"a plane-wave cutoff of {_energy(encut)}")
    mesh = kpoint_mesh(stage, citations, notes)
    if mesh:
        parts.append(mesh)
    smear = smearing(stage, citations, notes)
    if smear:
        parts.append(smear)
    return parts


def _relaxation_sentence(stage: dict, citations: Citations, notes: list[str], *, lead: str) -> str:
    isif, ibrion = _setting(stage, "ISIF"), _setting(stage, "IBRION")
    degrees = ISIF_DEGREES.get(isif, f"structure (ISIF = {isif})")
    algorithm = IBRION_ALGORITHMS.get(ibrion)
    settings = _electronic_settings(stage, citations, notes)
    criteria = _convergence_criteria(stage)
    return (f"{lead} {degrees} were optimised" + (f" with {algorithm}" if algorithm else "")
            + (f", using {_join(settings)}" if settings else "")
            + (f", with convergence criteria of {_join(criteria)}" if criteria else "") + ".")


def _convergence_criteria(stage: dict) -> list[str]:
    """The requested (INCAR) convergence criteria, never a claim that they were reached."""

    criteria = []
    ediff = _setting(stage, "EDIFF")
    if isinstance(ediff, (int, float)) and not isinstance(ediff, bool):
        criteria.append(f"{_energy(ediff)} for the electronic self-consistency")
    ediffg = _setting(stage, "EDIFFG")
    if isinstance(ediffg, (int, float)) and not isinstance(ediffg, bool):
        criteria.append(f"{_number(abs(ediffg))} eV Å⁻¹ for the residual forces" if ediffg < 0
                        else f"{_energy(ediffg)} for the ionic energy change")
    return criteria


def achieved_convergence_sentence(relaxation: dict | None, notes: list[str], nsw: Any = None) -> str | None:
    """What the final relaxation's vasprun.xml shows (pymatgen's convergence tests), never the criteria.

    Electronic: the last electronic cycle converged within NELM. Ionic: the relaxation ended before its
    NSW limit, which VASP does when the EDIFFG criterion is met.
    """

    reported = (relaxation or {}).get("vasp_reported") if isinstance(relaxation, dict) else None
    if not isinstance(reported, dict):
        return None
    ionic, electronic = reported.get("converged_ionic"), reported.get("converged_electronic")
    if ionic is True and electronic is True:
        steps = relaxation.get("ionic_steps")
        if not (isinstance(steps, int) and steps > 0):
            return None
        limit = f"the limit of {nsw} steps set by NSW" if isinstance(nsw, int) and nsw > steps else "its step limit"
        return (f"In the final relaxation, the last electronic cycle converged and the ionic relaxation ended after "
                f"{steps} step{'s' if steps != 1 else ''}, before {limit}.")
    if ionic is False or electronic is False:
        notes.append("The final relaxation's vasprun.xml does not show convergence; only the requested criteria are stated.")
    return None


def geometry_paragraph(relax_stages: list[dict], convergence: dict | None, citations: Citations, notes: list[str],
                       relaxation: dict | None = None) -> str | None:
    if not relax_stages:
        return None
    sentences = []
    if len(relax_stages) == 2 and all(_available(s) for s in relax_stages):
        first, second = relax_stages
        sentences.append(_relaxation_sentence(first, citations, notes, lead="The structure was relaxed in two successive passes. In the first, the"))
        criteria = _convergence_criteria(second)
        same = all(_setting(first, k) == _setting(second, k) for k in ("ENCUT", "ISIF", "IBRION", "ISMEAR", "SIGMA"))
        if same and criteria:
            sentences.append(f"The second pass started from the resulting structure with the same settings and convergence criteria of {_join(criteria)}.")
        else:
            sentences.append(_relaxation_sentence(second, citations, notes, lead="In the second pass, starting from the resulting structure, the"))
    else:
        readable = [stage for stage in relax_stages if _available(stage)]
        for position, stage in enumerate(readable):
            lead = "The" if position == 0 else "In a further relaxation, the"
            sentences.append(_relaxation_sentence(stage, citations, notes, lead=lead))
    readable_relax = [stage for stage in relax_stages if _available(stage)]
    nsw = _setting(readable_relax[-1], "NSW") if readable_relax else None
    achieved = achieved_convergence_sentence(relaxation, notes, nsw)
    if achieved:
        sentences.append(achieved)
    sentence = convergence_sentence(convergence, notes)
    if sentence:
        sentences.append(sentence)
    return " ".join(sentences) or None


def convergence_sentence(summary: dict | None, notes: list[str]) -> str | None:
    if not isinstance(summary, dict) or summary.get("status") in (None, "unavailable"):
        return None
    # A v1.11.0-and-earlier record (the check was removed in v2.0.0). A geometry
    # the check did not accept is described by its recorded probe values only.
    accepted = summary.get("status") == "accepted"
    policy = summary.get("policy") or {}
    acceptance = policy.get("acceptance") or {}
    attempts = [a for a in summary.get("attempts") or [] if isinstance(a, dict)]
    final = attempts[-1] if attempts else {}
    probe = final.get("probe_encut") or policy.get("probe_encut")
    if probe is None:
        return None
    observed = []
    if final.get("probe_max_force_ev_a") is not None:
        observed.append(f"a maximum residual force of {_number(round(final['probe_max_force_ev_a'], 6))} eV Å⁻¹")
    if final.get("probe_pressure_kbar") is not None:
        observed.append(f"a hydrostatic pressure of {final['probe_pressure_kbar']:.2f} kbar".replace("-", "−"))
    if final.get("probe_max_stress_kbar") is not None:
        observed.append(f"a largest stress component of {final['probe_max_stress_kbar']:.2f} kbar".replace("-", "−"))
    limits = [
        f"{_number(acceptance['max_force_ev_a'])} eV Å⁻¹" if acceptance.get("max_force_ev_a") is not None else None,
        f"{_number(acceptance['max_abs_pressure_kbar'])} kbar" if acceptance.get("max_abs_pressure_kbar") is not None else None,
        f"{_number(acceptance['max_abs_stress_component_kbar'])} kbar" if acceptance.get("max_abs_stress_component_kbar") is not None else None,
    ]
    refined = accepted and summary.get("accepted_stage") == "refinement"
    text = f"The relaxed geometry was then checked by a single-point calculation at a plane-wave cutoff of {_energy(probe)}"
    if refined:
        text = (f"The relaxed geometry was checked by a single-point calculation at a plane-wave cutoff of {_energy(probe)}; "
                f"it did not meet the acceptance criteria, was relaxed once more at {_energy(summary.get('accepted_encut'))} "
                f"and was accepted after a second check at {_energy(probe)}")
    if observed:
        text += f", which gave {_join(observed)}"
    if accepted and all(limits):
        text += f" ({'limits' if refined else 'acceptance limits'} {limits[0]}, {limits[1]} and {limits[2]})"
    return text + "."


def _available(stage: dict) -> bool:
    return bool((stage.get("vasp") or {}).get("available"))


def band_path_phrase(stage: dict, versions: dict, citations: Citations, notes: list[str],
                     cell_check: Callable | None = None) -> str:
    """The band path, named and cited only as far as the evidence shows.

    The Setyawan–Curtarolo convention is pymatgen-core's ``HighSymmKpath`` default, and atomate2 passes no
    ``kpath_kwargs``; that holds for the releases in the rule's verified ``applies`` ranges. The text names
    the convention only when the recorded pymatgen-core and atomate2 versions are inside such a range and
    no ``KPOINTS`` label contradicts it (labels can rule a convention out, never establish it). It then
    checks whether the cell was the convention's standard primitive cell (``standard_cell``).
    """

    rule = method_references("electronic_kpath")
    applies = method_applies("electronic_kpath", versions)
    vocabulary = set((rule.get("label_vocabulary") or {}).get("labels") or [])
    labels = stage.get("kpoints_labels") or {}
    foreign = sorted(set(labels.get("labels") or []) - vocabulary) if labels.get("available") and vocabulary else []
    name = stage_name(stage)
    if applies["status"] == "unrecorded":
        missing = applies["missing"]
        notes.append(f"The band-path convention of {name} could not be confirmed: the "
                     f"{' and '.join(missing)} version{'s were' if len(missing) > 1 else ' was'} not recorded for this run. "
                     "Check which convention generated the path before citing one.")
    elif applies["status"] == "unmapped":
        recorded = ", ".join(f"{package} {version}" for package, version in applies["versions"].items())
        notes.append(f"The band-path convention of {name} could not be confirmed: {recorded} has no verified "
                     "band-path record in the registry. Check which convention generated the path before citing one.")
    elif foreign:
        notes.append(f"The k-point labels of {name} ({', '.join(foreign)}) are not Setyawan–Curtarolo labels, so "
                     "that convention is not named. Check which convention generated the path before citing one.")
    if applies["status"] not in ("mapped", "universal") or foreign:
        return "along a high-symmetry k-point path"
    check = (cell_check or _default_cell_check)((stage.get("vasp") or {}).get("initial_structure"), versions)
    if check.get("status") == "differs":
        notes.append(f"The cell of {name} is not the Setyawan–Curtarolo standard primitive cell (pymatgen-core "
                     f"{check['versions']['pymatgen-core']}, spglib {check['versions']['spglib']}). The convention's "
                     "path is defined for that cell, so its labels may not mark the intended high-symmetry points; "
                     "check the path before use.")
    elif check.get("status") != "matches":
        notes.append(f"Whether the cell of {name} is the Setyawan–Curtarolo standard primitive cell could not be "
                     f"checked: {check.get('reason') or 'no reason recorded'}.")
    return "along the high-symmetry path of Setyawan and Curtarolo" + citations.cite(rule["cite"])


def _default_cell_check(initial_structure, versions):
    from publication_methods.standard_cell import sc_standard_cell_check

    return sc_standard_cell_check(initial_structure, versions)


def electronic_sentences(stages: list[dict], citations: Citations, notes: list[str], versions: dict | None = None,
                         cell_check: Callable | None = None) -> list[str]:
    sentences = []
    for stage in stages:
        kind = stage.get("stage_type")
        settings = _electronic_settings(stage, citations, notes)
        using = f" using {_join(settings)}" if settings else ""
        icharg = _setting(stage, "ICHARG")
        restart = icharg == 11
        name = FUNCTIONAL_SHORT.get(functional(stage) or "", "")
        prefix = f"{name} " if name else ""
        if kind == "static":
            sentences.append(f"A self-consistent {prefix}static calculation was performed{using}.")
        elif kind == "dos":
            how = "non-self-consistently from the converged charge density of the preceding static calculation" if restart else "self-consistently"
            sentences.append(f"The {prefix}electronic density of states was computed {how}{using}.")
        elif kind == "band_structure":
            kpoints = (stage.get("vasp") or {}).get("kpoints") or {}
            path = band_path_phrase(stage, versions or {}, citations, notes, cell_check)
            settings = _electronic_settings(stage, citations, notes)
            if restart:
                text = f"The {prefix}band structure was computed non-self-consistently from the converged charge density {path}"
            elif kpoints.get("zero_weight_count"):
                mesh_settings = [s for s in settings if "k-point" not in s]
                text = (f"The {prefix}band structure was computed self-consistently, with {kpoints['zero_weight_count']} "
                        f"zero-weight k-points {path} added to the weighted mesh")
                settings = mesh_settings
            else:
                text = f"The {prefix}band structure was computed {path}"
            sentences.append(text + (f", using {_join(settings)}" if settings else "") + ".")
    return sentences


def _versions(evidence: dict, submission_spec: dict | None) -> dict[str, str]:
    """Recorded package versions: POWER's runtime record, else the prepared (parity-checked) versions."""

    runtime = evidence.get("runtime") or {}
    if runtime.get("available"):
        return dict(runtime.get("packages") or {})
    prepared = ((submission_spec or {}).get("runtime_parity") or {}).get("packages")
    return {str(k): str(v) for k, v in (prepared or {}).items() if isinstance(v, str)}


def _pymatgen_core_detail(versions: dict) -> str | None:
    """pymatgen-core ships the code BMD uses (input sets, k-paths, phase diagrams): show its version beside
    pymatgen's when it was recorded (spec question 6)."""
    core = versions.get("pymatgen-core")
    return f"pymatgen-core {core}" if core else None


def software_mention(name: str, version: str | None, citations: Citations, notes: list[str], *, cite: bool = True,
                     detail: str | None = None) -> str:
    """``display version (detail) [n]``. ``detail`` names a recorded companion package (pymatgen-core for
    pymatgen); citation guidance stays keyed to ``name`` and ``version`` alone."""
    registry = citations.registry
    display = registry["software"][name]["display"]
    guidance = software_guidance(name, version, registry)
    label = f"{display} {version}" if version else display
    if detail:
        label += f" ({detail})"
    if guidance["status"] == "mapped":
        return label + (citations.cite(guidance["cite"]) if cite else "")
    if guidance["status"] == "unmapped":
        notes.append(f"{display} {version} has no verified citation guidance in the registry; cite it as that release asks.")
    else:
        notes.append(f"The {display} version was not recorded for this run, so no version-specific citation was added.")
    return label


def _bmd_standard_version(submission_spec: dict | None) -> int:
    """The BMD standard version the submission records (``bmd_standard.version``), or 0 if none."""

    record = (submission_spec or {}).get("bmd_standard")
    version = record.get("version") if isinstance(record, dict) else None
    return version if isinstance(version, int) and not isinstance(version, bool) else 0


def is_standard_pre_relax(executed: list[dict], position: int) -> bool:
    """Whether executed stage ``position`` is the r2SCAN standard's PBEsol pre-relaxation: a PBEsol
    relaxation directly followed by an r2SCAN relaxation (``r2scan_standard.is_pre_relax_position``).
    Any other PBEsol stage (phonons, Custom) is PBEsol in its own right, not part of the standard."""

    stage = executed[position]
    following = executed[position + 1] if position + 1 < len(executed) else None
    return (stage.get("stage_type") == "relax" and functional(stage) == "pbesol" and following is not None
            and following.get("stage_type") == "relax" and functional(following) == "r2scan")


def _r2scan_standard_sentence(executed: list[dict], versions: dict, citations: Citations, notes: list[str]) -> str:
    """The r2SCAN standard in the wording of r2SCAN spec section 2.5 (a), with the versions the run recorded.

    A run whose stages are all the standard's MP24 jobs gets the wording as signed. A run with other
    stages on the standard's geometry (the HSE06 density of states and band structure) says which
    stages are the standard's, and that the others used the same PAW datasets (MP24's POTCAR table,
    one per element across the calculation; ``backend.calculations.potcar_symbol_set``).
    """

    _note_pending_cite("mp_r2scan_input_set", "the Materials Project r²SCAN workflow", notes)
    atomate2, core = versions.get("atomate2"), versions.get("pymatgen-core")
    workflow = ("the Materials Project r²SCAN workflow ("
                + (f"atomate2 {atomate2} " if atomate2 else "atomate2 ") + "MP24DoubleRelaxStaticMaker, "
                + (f"pymatgen-core {core} " if core else "pymatgen-core ") + "MP24RelaxSet/MP24StaticSet)"
                + citations.cite(method_references("mp_r2scan_input_set")["cite"]))
    others = [s for i, s in enumerate(executed)
              if functional(s) != "r2scan" and not is_standard_pre_relax(executed, i)]
    if not others:
        return f"The calculations used r²SCAN with {workflow}, unmodified, applied consistently to every calculation."
    kinds = _join(sorted({f"{FUNCTIONAL_SHORT.get(functional(s), 'other')} {STAGE_NOUNS[s['stage_type']]}"
                          for s in others}))
    return (f"The geometry was optimised with {workflow}, unmodified, as BMD applies it consistently to every "
            f"calculation; the {kinds} calculations were performed on that geometry with the same PAW datasets "
            "(the MP24 choice of dataset for each element).")


# The two limitations of the r2SCAN standard (r2SCAN spec section 4.4, amendment of 27 Dec 2026),
# stated in the Methods text and on the website, never corrected by a setting.
R2SCAN_LIMITATIONS = (
    "No Hubbard U is applied, so residual self-interaction error remains for localised d and f states: "
    "band gaps, magnetic moments and redox energies of correlated oxides, and the 4f shells of lanthanide "
    "datasets that treat the 4f electrons as valence, are affected",
    "No long-range dispersion correction is applied, so layered and molecular solids are underbound, with "
    "interlayer spacings too large and binding too weak",
)


def _r2scan_limitations(citations: Citations, notes: list[str]) -> str:
    """The two limitations of the r2SCAN standard (r2SCAN spec section 4.4), stated, not corrected."""

    _note_pending_cite("r2scan_limitations", "the r²SCAN limitation for localised d and f states", notes)
    first, second = R2SCAN_LIMITATIONS
    return ("Two limitations of r²SCAN as applied here are not corrected by any setting. First, "
            + first[0].lower() + first[1:]
            + citations.cite(method_references("r2scan_limitations")["cite"])
            + ". Second, " + second[0].lower() + second[1:] + ".")


def standard_statement() -> dict:
    """The website's statement of the BMD standard: r2SCAN spec section 2.5 (a) and the 4.4 limitations.

    The wording is the registry's ``mp_r2scan_input_set`` description, the one the Methods text renders.
    """

    wording = method_references("mp_r2scan_input_set")["description"]
    return {
        # "r2SCAN" keeps its lower-case r even where it opens a sentence.
        "wording": wording + ".",
        "limitations": [f"{text}." for text in R2SCAN_LIMITATIONS],
    }


def build_methods(evidence: dict | None, *, result: dict | None = None, submission_spec: dict | None = None,
                  cell_check: Callable | None = None) -> dict:
    """The Methods section of one result an ended job returned: the stages in ``evidence`` (those that
    returned a VASP result) are described, then the job's state and the other stages' outcomes.

    ``cell_check``: the standard-cell comparison for band structures (``standard_cell``); injectable for tests.
    """

    registry = load_registry()
    citations, notes = Citations(registry), []
    evidence = evidence if isinstance(evidence, dict) else {}
    stages = [s for s in evidence.get("stages") or [] if isinstance(s, dict)]
    if not stages or not any(_available(s) for s in stages):
        return unavailable_methods("calculation", "The executed settings could not be read from this run's outputs.")
    for stage in stages:
        if not _available(stage):
            notes.append(f"The executed settings of {stage_name(stage)} could not be read; it is not described.")
    executed = [s for s in stages if _available(s)]
    versions = _versions(evidence, submission_spec)
    paragraphs = []

    # Electronic-structure method common to every stage.
    vasp_versions = sorted({str((s["vasp"].get("generator") or {}).get("version") or "").strip() for s in executed} - {""})
    if len(vasp_versions) > 1:
        notes.append(f"The stages ran different VASP versions ({', '.join(vasp_versions)}).")
    if not vasp_versions:
        notes.append("The VASP version was not recorded in vasprun.xml.")
    vasp = f"VASP {', '.join(vasp_versions)}" if vasp_versions else "VASP"
    vasp += citations.cite(software_guidance("vasp", vasp_versions[0] if vasp_versions else None, registry)["cite"])
    datasets = []
    for stage in executed:
        for potcar in stage["vasp"].get("potcars") or []:
            title = potcar.get("titel")
            if title and title not in datasets:
                datasets.append(title)
    paw = "the projector augmented-wave (PAW) method" + citations.cite(method_references("paw")["cite"])
    if datasets:
        paw += f" with the {_join(datasets)} dataset{'s' if len(datasets) > 1 else ''}"
    else:
        notes.append("The PAW datasets were not recorded in vasprun.xml.")
    first = [f"Density functional theory calculations were performed with the plane-wave code {vasp}, using {paw}."]

    functionals = []
    for stage in executed:
        name = functional(stage)
        if name is None:
            notes.append(f"The exchange–correlation functional of {stage_name(stage)} could not be identified from its settings.")
        elif stage.get("theory") and stage["theory"] != name:
            notes.append(f"{stage_name(stage)} was specified as {stage['theory']} but executed with {name} settings.")
        if name and name not in [f for f, _ in functionals]:
            functionals.append((name, stage))
    for name, _ in functionals:
        _note_pending_cite(FUNCTIONAL_PHRASES[name][1], FUNCTIONAL_SHORT[name], notes)
    if len(functionals) == 1:
        phrase, rule = FUNCTIONAL_PHRASES[functionals[0][0]]
        first.append(f"Exchange and correlation were described with {phrase}{citations.cite(method_references(rule)['cite'])}.")
    elif functionals:
        parts = []
        for name, _ in functionals:
            phrase, rule = FUNCTIONAL_PHRASES[name]
            kinds = sorted({STAGE_NOUNS[s['stage_type']] for s in executed if functional(s) == name})
            parts.append(f"{phrase}{citations.cite(method_references(rule)['cite'])} for the {_join(kinds)} calculations")
        first.append(f"Exchange and correlation were described with {_join(parts)}.")
    r2scan_standard = any(functional(s) == "r2scan" for s in executed) and _bmd_standard_version(submission_spec) >= 3
    if r2scan_standard:
        first.append(_r2scan_standard_sentence(executed, versions, citations, notes))
    treatments: dict[str, list[str]] = {}
    for stage in executed:
        for part in _treatments(stage, citations, notes):
            kinds = treatments.setdefault(part, [])
            if STAGE_NOUNS[stage["stage_type"]] not in kinds:
                kinds.append(STAGE_NOUNS[stage["stage_type"]])
    everywhere = [part for part, kinds in treatments.items() if len(kinds) == len({s["stage_type"] for s in executed})]
    if everywhere:
        first.append(f"All calculations included {_join(everywhere)}.")
    for part, kinds in treatments.items():
        if part not in everywhere:
            first.append(f"The {_join(kinds)} calculations included {part}.")
    workflow = [software_mention("atomate2", versions.get("atomate2"), citations, notes),
                software_mention("pymatgen", versions.get("pymatgen"), citations, notes,
                                 detail=_pymatgen_core_detail(versions))]
    first.append(f"Calculations were set up and run with {workflow[0]}, with input generation and analysis by {workflow[1]}.")
    paragraphs.append(" ".join(first))
    if r2scan_standard:
        paragraphs.append(_r2scan_limitations(citations, notes))

    relax = [s for s in executed if s.get("stage_type") == "relax"]
    relaxation = final_relaxation_record(result, [s.get("stage_type") for s in stages])
    geometry = geometry_paragraph(relax, (result or {}).get("geometry_convergence"), citations, notes,
                                  relaxation=relaxation)
    if geometry:
        paragraphs.append(geometry)
    electronic = electronic_sentences([s for s in executed if s.get("stage_type") in ("static", "dos", "band_structure")],
                                      citations, notes, versions, cell_check)
    if electronic:
        paragraphs.append(" ".join(electronic))
    phonon_stage = next((s for s in executed if s.get("stage_type") == "phonon_forces"), None)
    if phonon_stage is not None:
        paragraphs.append(phonon_paragraph(phonon_stage, evidence, versions, citations, notes,
                                           relaxation=relaxation))
    outcome = outcome_paragraph(result, notes)
    if outcome:
        paragraphs.append(outcome)

    return finish_methods("calculation", paragraphs, citations, notes)


# How a job that did not complete ended, by its Slurm state (item 31, 28 Dec 2026).
_JOB_ENDED_AS = {
    "TIMEOUT": "reached its walltime",
    "FAILED": "failed",
    "CANCELLED": "was cancelled",
    "OUT_OF_MEMORY": "ran out of memory",
    "NODE_FAIL": "ended when its node failed",
    "PREEMPTED": "was preempted",
    "DEADLINE": "reached its deadline",
    "BOOT_FAIL": "could not start on its node",
}


def stage_outcome_records(result: dict | None) -> dict[int, dict] | None:
    """Each stage's record with its outcome, by 1-based stage, as the result records them; None when
    the result records no stage outcomes."""

    stages = (((result or {}).get("stage_execution") or {}).get("stages")) or []
    records = {stage["stage"]: stage for stage in stages
               if isinstance(stage, dict) and isinstance(stage.get("stage"), int)
               and isinstance(stage.get("outcome"), dict)}
    return records or None


def described_stages(result: dict | None) -> set[int] | None:
    """The stages Methods describe: those that returned a VASP result (converged, or returned with
    convergence not assessed). None for every stage, when a successful result records no stage
    outcomes; none when a result without values records none."""

    from backend.remote_result_parser import STAGE_CONVERGED, STAGE_NOT_ASSESSED

    records = stage_outcome_records(result)
    if records is None:
        return None if (result or {}).get("status") == "success" else set()
    return {index for index, record in records.items()
            if record["outcome"].get("status") in (STAGE_CONVERGED, STAGE_NOT_ASSESSED)}


def outcome_paragraph(result: dict | None, notes: list[str]) -> str:
    """The job's state, when it did not complete, and each stage that returned no result, in the
    words the results use (item 31: the job's state in the text, finished stages only)."""

    from backend.remote_result_parser import STAGE_NOT_ASSESSED, STAGE_NOT_CONVERGED, STAGE_NOT_FINISHED

    result = result or {}
    sentences = []
    words = str(result.get("job_state") or "").strip().upper().split()
    state = words[0] if words else ""
    if state and state != "COMPLETED":
        sentences.append(f"The job did not complete: it {_JOB_ENDED_AS.get(state, 'ended')} ({state}); "
                         "only the stages that returned a VASP result are described.")
    for index, record in sorted((stage_outcome_records(result) or {}).items()):
        outcome = record["outcome"]
        name = stage_name({"index": index, "stage_type": record.get("stage_type")})
        title = name[:1].upper() + name[1:]
        if outcome.get("status") == STAGE_NOT_CONVERGED:
            statement = outcome.get("statement") or "VASP did not converge this stage; no result is provided"
            sentences.append(f"{title}: {statement}.")
        elif outcome.get("status") == STAGE_NOT_FINISHED:
            reason = f" ({outcome['reason']})" if outcome.get("reason") else ""
            sentences.append(f"{title} did not finish{reason} and is not described.")
        elif outcome.get("status") == STAGE_NOT_ASSESSED:
            reason = (outcome.get("convergence_assessment") or {}).get("reason") or outcome.get("reason") or ""
            notes.append(f"{title}: Convergence not assessed (BMD defect): {reason}.")
    assessment = result.get("convergence_assessment") or {}
    if assessment.get("status") == STAGE_NOT_ASSESSED:
        notes.append(f"Convergence not assessed (BMD defect): {assessment.get('reason') or ''}.")
    return " ".join(sentences)


def unavailable_methods(subject: str, reason: str) -> dict:
    return {"schema": METHODS_SCHEMA, "schema_version": METHODS_SCHEMA_VERSION, "subject": subject,
            "status": "unavailable", "reason": reason}


def finish_methods(subject: str, paragraphs: list[str], citations: Citations, notes: list[str]) -> dict:
    """The Methods document of any subject: one numbering, pending references noted, text and BibTeX."""

    registry = citations.registry
    for number, key in citations.pending():
        notes.append(f"Reference [{number}] ({registry['references'][key]['label']}) is pending verification and is not in the BibTeX.")
    references = [reference_entry(number, key, registry["references"][key]) for number, key in enumerate(citations.order, start=1)]
    text = "\n\n".join(paragraphs) + "\n\nReferences\n\n" + "\n".join(f"[{r['number']}] {r['text']}" for r in references)
    return {
        "schema": METHODS_SCHEMA,
        "schema_version": METHODS_SCHEMA_VERSION,
        "subject": subject,
        "status": "complete" if not notes else "review",
        "paragraphs": paragraphs,
        "references": references,
        "notes": list(dict.fromkeys(notes)),
        "text": text,
        "bibtex": bibtex(citations.order, registry["references"]),
    }


def _cif_lattice(cif: Any) -> dict | None:
    values = {}
    for key, tag in (("a", "_cell_length_a"), ("b", "_cell_length_b"), ("c", "_cell_length_c"),
                     ("alpha", "_cell_angle_alpha"), ("beta", "_cell_angle_beta"), ("gamma", "_cell_angle_gamma")):
        match = re.search(rf"^{tag}\s+([-+0-9.eE]+)", str(cif or ""), flags=re.M)
        if not match:
            return None
        values[key] = float(match.group(1))
    return values


def final_relaxation_record(result: dict | None, stage_types: list) -> dict | None:
    """Convergence and final cell of the last relaxation, as the parsed result records them.

    ``geometry_relaxation`` when the run has that diagnostic; otherwise the result's own VASP
    convergence flags and final structure, but only when the reported VASP output is that relaxation
    (the workflow ends with it, or with the phonon stage that follows it).
    """

    result = result or {}
    record = dict(result.get("geometry_relaxation") or {}) if isinstance(result.get("geometry_relaxation"), dict) else {}
    reported_is_relax = bool(stage_types) and (
        stage_types[-1] == "relax" or (len(stage_types) >= 2 and stage_types[-1] == "phonon_forces" and stage_types[-2] == "relax"))
    if not reported_is_relax and not record:
        return None
    if not isinstance(record.get("vasp_reported"), dict) and reported_is_relax:
        record["vasp_reported"] = {"converged_ionic": result.get("ionic_convergence"),
                                   "converged_electronic": result.get("electronic_convergence")}
        record.setdefault("ionic_steps", result.get("ionic_steps"))
    if not ((record.get("cell_change") or {}).get("final")) and reported_is_relax:
        lattice = _cif_lattice((result.get("viewer") or {}).get("cif"))
        if lattice:
            record["cell_change"] = {"final": lattice}
    return record or None


def _is_relaxed_cell(unit_lattice, relaxation) -> bool:
    """Whether Phonopy's unit cell has the lattice of the final relaxed structure (lengths and angles)."""

    final = (((relaxation or {}).get("cell_change") or {}).get("final")) if isinstance(relaxation, dict) else None
    if not isinstance(unit_lattice, dict) or not isinstance(final, dict):
        return False
    keys = ("a", "b", "c", "alpha", "beta", "gamma")
    try:
        return all(abs(float(unit_lattice[k]) - float(final[k])) <= 1e-3 for k in keys)
    except (KeyError, TypeError, ValueError):
        return False


def phonon_paragraph(stage: dict, evidence: dict, versions: dict, citations: Citations, notes: list[str],
                     relaxation: dict | None = None) -> str:
    phonopy = evidence.get("phonopy") or {}
    recorded = phonopy.get("version") if phonopy.get("available") else None
    if recorded and versions.get("phonopy") and versions["phonopy"] != recorded:
        notes.append(f"phonopy.yaml was written by Phonopy {recorded}, but the runtime record lists {versions['phonopy']}; the citation follows phonopy.yaml.")
    if not recorded:
        notes.append("phonopy.yaml could not be read; the Phonopy version is taken from the runtime record.")
    sentences = [f"Harmonic phonons were calculated by the finite-displacement method with "
                 f"{software_mention('phonopy', recorded or versions.get('phonopy'), citations, notes)}."]
    amplitudes = phonopy.get("displacement_amplitudes_angstrom") or []
    matrix = phonopy.get("supercell_matrix")
    atoms = (phonopy.get("atoms") or {}).get("supercell")
    if atoms is None and matrix and (phonopy.get("atoms") or {}).get("unit_cell"):
        atoms = abs(round(_determinant(matrix))) * phonopy["atoms"]["unit_cell"]
    relaxed = _is_relaxed_cell(phonopy.get("unit_cell_lattice"), relaxation)
    if matrix and not relaxed:
        notes.append("Phonopy's unit cell could not be matched to the final relaxed cell in the results; the supercell is described relative to Phonopy's unit cell.")
    cell = _supercell_phrase(matrix, atoms, phonopy.get("supercell_lattice"),
                             base="the relaxed cell" if relaxed else "Phonopy's unit cell")
    count = phonopy.get("displacement_count")
    found = stage.get("force_calculations")
    declared = stage.get("force_calculations_declared") or []
    if len(amplitudes) == 1 and cell and count:
        sentences.append(f"Atomic displacements of {_number(amplitudes[0])} Å were applied in {cell}.")
        if found == count and declared in ([], [count]):
            sentences.append("Phonopy generated a single displacement, and one force calculation was performed for it."
                             if count == 1 else
                             f"Phonopy generated {count} displacements, and one force calculation was performed for each.")
        else:
            sentences.append("Phonopy generated a single displacement." if count == 1
                             else f"Phonopy generated {count} displacements.")
            if found and found != count:
                notes.append(f"phonopy.yaml lists {count} displacements, but {found} force calculations were found.")
            elif not found:
                notes.append("The displacement force calculations were not found, so their number could not be checked against phonopy.yaml.")
    elif cell:
        sentences.append(f"The force constants were obtained from {cell}.")
        notes.append("The phonon displacements could not be read from phonopy.yaml.")
    force_settings = _electronic_settings(stage, citations, notes)
    name = FUNCTIONAL_SHORT.get(functional(stage) or "")
    sentences.append(f"The forces were calculated{' with ' + name if name else ''}"
                     + (f" using {_join(force_settings)}" if force_settings else "")
                     + f", with an electronic convergence criterion of {_energy(_setting(stage, 'EDIFF'))}.")
    qpath = "Phonon dispersions were evaluated along the high-symmetry path of Hinuma et al." + citations.cite(method_references("phonon_qpath")["cite"])
    qpath += f", generated with {software_mention('seekpath', versions.get('seekpath'), citations, notes)}"
    dos = evidence.get("phonon_dos") or {}
    if dos.get("available") and "tetrahedron" in str(dos.get("method", "")).lower():
        qpath += ", and the phonon density of states with the tetrahedron method"
    sentences.append(qpath + ".")
    if phonopy.get("symmetry_tolerance") is not None:
        sentences.append(f"Phonopy used a symmetry tolerance of {_number(phonopy['symmetry_tolerance'])} Å.")
    return " ".join(sentences)


def _supercell_phrase(matrix, atoms, lattice, base: str = "the relaxed cell") -> str | None:
    """The supercell: size, shape and the exact supercell matrix relative to Phonopy's unit cell."""

    if not matrix:
        return None
    size = f"{atoms}-atom " if atoms else ""
    shape = ""
    if isinstance(lattice, dict) and all(isinstance(lattice.get(k), (int, float)) for k in ("a", "b", "c", "alpha", "beta", "gamma")):
        lengths = [round(lattice[k], 3) for k in ("a", "b", "c")]
        angles = [round(lattice[k], 2) for k in ("alpha", "beta", "gamma")]
        length_text = (f"a = b = c = {_number(lengths[0])} Å" if len(set(lengths)) == 1
                       else f"a = {_number(lengths[0])} Å, b = {_number(lengths[1])} Å, c = {_number(lengths[2])} Å")
        angle_text = (f"α = β = γ = {_number(angles[0])}°" if len(set(angles)) == 1
                      else f"α = {_number(angles[0])}°, β = {_number(angles[1])}°, γ = {_number(angles[2])}°")
        shape = f" ({length_text}; {angle_text})"
    if all(matrix[i][j] == 0 for i in range(3) for j in range(3) if i != j):
        return f"a {size}{' × '.join(str(matrix[i][i]) for i in range(3))} supercell of {base}{shape}"
    rows = ", ".join("[" + ", ".join(str(v).replace("-", "−") for v in row) + "]" for row in matrix)
    return f"a {size}supercell{shape}, built from {base} with the supercell matrix [{rows}]"


def _determinant(m: list[list[int]]) -> float:
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def _author_list(authors: list[list[str]]) -> str:
    names = [f"{given} {family}" for family, given in authors]
    if len(names) > MAX_LISTED_AUTHORS:
        return f"{names[0]} et al."
    return _join(names)


def reference_entry(number: int, key: str, entry: dict) -> dict:
    if entry.get("status") != "verified":
        return {"number": number, "key": key, "pending": True, "text": f"Reference pending verification: {entry['label']}."}
    source = entry["journal"]
    if entry.get("type") == "preprint":
        source = f"arXiv:{entry['eprint']}"
    else:
        if entry.get("volume"):
            source += f" {entry['volume']}"
        if entry.get("pages"):
            source += f", {entry['pages']}"
    text = f"{_author_list(entry['authors'])}, {entry['title']}, {source} ({entry['year']})."
    link = f"https://doi.org/{entry['doi']}" if entry.get("doi") else f"https://arxiv.org/abs/{entry['eprint']}"
    return {"number": number, "key": key, "pending": False, "text": f"{text} {link}", "doi": entry.get("doi")}


def bibtex(order: list[str], references: dict) -> str:
    blocks = []
    for key in order:
        entry = references[key]
        if entry.get("status") != "verified":
            continue
        authors = " and ".join(f"{family}, {given}" for family, given in entry["authors"])
        if entry.get("type") == "preprint":
            fields = [("author", authors), ("title", f"{{{entry['title']}}}"), ("year", entry["year"]),
                      ("eprint", entry["eprint"]), ("archivePrefix", "arXiv")]
            kind = "misc"
        else:
            fields = [("author", authors), ("title", f"{{{entry['title']}}}"), ("journal", entry["journal"]),
                      ("volume", entry.get("volume")), ("number", entry.get("issue")),
                      ("pages", str(entry["pages"]).replace("–", "--") if entry.get("pages") else None),
                      ("year", entry["year"]), ("doi", entry.get("doi"))]
            kind = "article"
        lines = [f"  {name} = {{{value}}}" for name, value in fields if value not in (None, "")]
        blocks.append(f"@{kind}{{{key},\n" + ",\n".join(lines) + "\n}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")
