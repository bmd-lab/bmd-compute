"""Publication Methods text for a completed structure search (gap 1, ``docs/methods-gaps-spec.md`` 2.3).

Built only from the frozen search plan (``search_plan.json``, verified against its digest by the caller),
the read-only search evidence from POWER (``search_evidence``), the finalists record and the executed
settings of the finalist statics (``evidence``), with citations from the verified registry. Deterministic
and offline. Nothing about the ladder is assumed: the functional, cutoffs, smearing, convergence
criteria and treatments of every step come from the plan's INCARs, so the text follows the plan through
any change of the BMD standard. Every rule assumes VASP, like ``render``.
"""

from __future__ import annotations

from typing import Any

from publication_methods.registry import load_registry, method_references, software_guidance
from publication_methods.render import (
    FUNCTIONAL_PHRASES,
    FUNCTIONAL_SHORT,
    IBRION_ALGORITHMS,
    ISIF_DEGREES,
    Citations,
    _convergence_criteria,
    _electronic_settings,
    _join,
    _note_pending_cite,
    _number,
    _treatments,
    finish_methods,
    functional,
    smearing,
    software_mention,
    unavailable_methods,
)

SUBJECT = "structure_search"
PROVISIONAL_NOTE = ("The structure-search methodology (screening ladder, defaults and resources) is provisional "
                    "and not validated (docs/structure_search.md, Status).")
# How USPEX 25.0 defines stopCrit, in BMD's words. Fixed composition: USPEX 25.0 manual, section 4.2
# "Population", variable stopCrit, printed page 31. Variable composition: section 4.13
# "Variable-composition searches", printed page 49.
STOP_CRITERION = {
    "fixed": "the search was to stop once the best structure had not changed for {n} generations, or after "
             "{generations} generations, whichever came first",
    "variable": "a structure could serve as a parent of new structures for at most {n} generations",
}
STOP_CRITERION_SOURCES = {
    "fixed": "USPEX 25.0 manual, section 4.2, p. 31",
    "variable": "USPEX 25.0 manual, section 4.13, p. 49",
}


def composition_kind(calculation_type: Any) -> str | None:
    """``fixed`` or ``variable`` from USPEX's calculationType (third digit 0 or 1), else None."""

    text = str(calculation_type or "")
    if len(text) == 3 and text.isdigit():
        return {"0": "fixed", "1": "variable"}.get(text[2])
    return None


def _step_stage(plan: dict, step: dict) -> dict:
    """A ladder step as the shared sentence helpers read a stage: the plan's INCAR and PAW datasets."""

    potcars = [{"element": row.get("element"), "titel": row.get("TITEL")}
               for row in (plan.get("potcar") or {}).get("elements") or []]
    return {"index": step.get("step"), "stage_type": "relax" if step.get("step") != 5 else "static",
            "vasp": {"incar": dict(step.get("incar") or {}), "potcars": potcars}}


def _step_functional(plan: dict, stage: dict) -> str | None:
    name = functional(stage)
    incar = stage["vasp"]["incar"]
    if name is None and not any(key in incar for key in ("GGA", "METAGGA", "LHFCALC")):
        # No functional tag: VASP takes the POTCARs' own functional (the plan's PAW set).
        if str((plan.get("potcar") or {}).get("functional") or "").upper().startswith("PBE"):
            return "pbe"
    return name


def _search_paragraph(plan: dict, citations: Citations, notes: list[str]) -> str:
    search = plan.get("search") or {}
    spec = search.get("spec") or {}
    runtime = (plan.get("runtime") or {}).get("uspex") or {}
    version = str(runtime.get("version") or "").strip() or None
    uspex = software_mention("uspex", version, citations, notes)
    formula = (plan.get("composition") or {}).get("search_formula") or "the requested composition"
    kind = composition_kind(spec.get("calculation_type"))
    parts = []
    if spec.get("min_atoms") is not None and spec.get("max_atoms") is not None:
        cells = search.get("cell_sizes") or []
        atoms = f"{spec['min_atoms']}–{spec['max_atoms']} atoms per cell" if spec["min_atoms"] != spec["max_atoms"] \
            else f"{spec['min_atoms']} atoms per cell"
        if cells and len(cells) > 1:
            atoms += f" (cells of {_join([str(c) for c in cells])} atoms)"
        parts.append(atoms)
    if spec.get("population_size") is not None:
        initial = spec.get("initial_population_size")
        parts.append(f"a population of {spec['population_size']}"
                     + (f" (initial population {initial})" if initial not in (None, spec["population_size"]) else ""))
    if spec.get("num_generations") is not None:
        parts.append(f"at most {spec['num_generations']} generations")
    pressure = spec.get("external_pressure_gpa")
    if isinstance(pressure, (int, float)) and not isinstance(pressure, bool):
        parts.append(f"an external pressure of {_number(pressure)} GPa")
    sentence = (f"Crystal structures of {formula} were searched with the evolutionary algorithm of {uspex}"
                + (f" at {'fixed' if kind == 'fixed' else 'variable'} composition" if kind else "")
                + (f", with {_join(parts)}" if parts else "") + ".")
    sentences = [sentence]
    n = spec.get("stop_criterion")
    if n is not None:
        if kind:
            text = STOP_CRITERION[kind].format(n=n, generations=spec.get("num_generations"))
            if kind == "fixed" and spec.get("num_generations") is None:
                text = text.split(", or after")[0]
            sentences.append(f"With the stopping criterion stopCrit = {n}, {text}.")
        else:
            sentences.append(f"The stopping criterion was stopCrit = {n}, as USPEX defines it.")
            notes.append("The plan does not record whether the search was at fixed or variable composition, "
                         "and USPEX defines stopCrit differently for the two; check its meaning before use.")
    seed = spec.get("random_seed")
    if seed is not None:
        sentences.append(f"The random seed was {seed}.")
        notes.append("Whether USPEX reproduces a search from its random seed has not been verified "
                     "(the plan's random_seed record).")
    sentences.append(f"The variation operators were the defaults of USPEX {version or ''}".rstrip()
                     + "; BMD Compute does not set them.")
    return " ".join(sentences)


def _ladder_paragraph(plan: dict, evidence: dict | None, citations: Citations, notes: list[str]) -> str | None:
    ladder = (plan.get("screening_and_ranking") or {}).get("steps") or []
    if not ladder:
        notes.append("The plan records no screening ladder; the search's steps are not described.")
        return None
    registry = citations.registry
    stages = [(_step_stage(plan, step), step) for step in ladder]
    vasp_version = (evidence or {}).get("vasp_version")
    if not vasp_version:
        notes.append("The VASP version of the search steps was not found (no surviving CalcFold vasprun.xml); "
                     "the finalist statics give their own.")
    vasp = f"VASP {vasp_version}" if vasp_version else "VASP"
    vasp += citations.cite(software_guidance("vasp", vasp_version, registry)["cite"])
    datasets = [row.get("TITEL") for row in (plan.get("potcar") or {}).get("elements") or [] if row.get("TITEL")]
    paw = "the PAW method" + citations.cite(method_references("paw")["cite"])
    if datasets:
        paw += f" with the {_join(datasets)} dataset{'s' if len(datasets) > 1 else ''}"
    lead = [f"Each candidate was relaxed in {len(ladder) - 1} steps and ranked by the energy of a final single "
            f"point, all with {vasp} and {paw}."]

    names = [_step_functional(plan, stage) for stage, _ in stages]
    if any(name is None for name in names):
        notes.append("The exchange–correlation functional of a search step could not be identified from the plan.")
    known = [name for name in dict.fromkeys(names) if name]
    for name in known:
        _note_pending_cite(FUNCTIONAL_PHRASES[name][1], FUNCTIONAL_SHORT[name], notes)
    if len(known) == 1 and None not in names:
        phrase, rule = FUNCTIONAL_PHRASES[known[0]]
        lead.append(f"Every step used {phrase}{citations.cite(method_references(rule)['cite'])}.")
    else:
        for name in known:
            phrase, rule = FUNCTIONAL_PHRASES[name]
            steps = [str(step["step"]) for (stage, step), n in zip(stages, names) if n == name]
            lead.append(f"Step{'s' if len(steps) > 1 else ''} {_join(steps)} used {phrase}"
                        f"{citations.cite(method_references(rule)['cite'])}.")

    treatment_sets = [tuple(_treatments(stage, citations, notes)) for stage, _ in stages]
    if treatment_sets and all(t == treatment_sets[0] for t in treatment_sets) and treatment_sets[0]:
        lead.append(f"Every step included {_join(list(treatment_sets[0]))}.")
        treatment_sets = [() for _ in treatment_sets]

    kpoint_rows = {row.get("step"): row for row in (plan.get("kpoints") or {}).get("steps") or []}
    kspacing = (((plan.get("screening_and_ranking") or {}).get("per_candidate") or {}).get("kspacing") or {}).get("steps") or {}
    sentences = []
    for (stage, step), treatments in zip(stages, treatment_sets):
        number = step.get("step")
        incar = stage["vasp"]["incar"]
        settings = []
        if incar.get("ENCUT") is not None:
            settings.append(f"a plane-wave cutoff of {_number(incar['ENCUT'])} eV")
        row = kpoint_rows.get(number) or {}
        rule = kspacing.get(str(number)) if row.get("replaced_by") else None
        if rule and rule.get("value") is not None:
            # INCAR policy 6: VASP's KSPACING, written for each candidate (USPEX's mesh set aside).
            settings.append(f"a k-point spacing (KSPACING) of {_number(rule['value'])} Å⁻¹")
        elif rule and rule.get("from_step") is not None:
            settings.append(f"a k-point spacing (KSPACING) set for each candidate from the band gap of step "
                            f"{rule['from_step']} by the rule of the Materials Project's MP24 input sets")
        elif row.get("replaced_by"):
            notes.append(f"The plan does not say how the k-point mesh of step {number} was chosen.")
        elif row.get("kresol") is not None:
            settings.append(f"Γ-centred k-point meshes of resolution {_number(row['kresol'])} × 2π Å⁻¹ "
                            "(USPEX KresolStart)")
        smear = smearing(stage, citations, notes)
        if smear:
            settings.append(smear)
        settings += list(treatments)
        criteria = _convergence_criteria(stage)
        if incar.get("NSW") in (0, None) or incar.get("IBRION") == -1:
            sentences.append(f"Step {number} was a single point" + (f" with {_join(settings)}" if settings else "")
                             + (f" and an electronic convergence criterion of {criteria[0]}" if criteria else "") + ".")
        else:
            degrees = ISIF_DEGREES.get(incar.get("ISIF"), f"structure (ISIF = {incar.get('ISIF')})")
            algorithm = IBRION_ALGORITHMS.get(incar.get("IBRION"))
            sentences.append(f"In step {number}, {degrees} were optimised" + (f" with {algorithm}" if algorithm else "")
                             + (f", using {_join(settings)}" if settings else "")
                             + (f", with convergence criteria of {_join(criteria)}" if criteria else "") + ".")

    # Plans of INCAR policy 5 only: per-candidate DFT-D3 on step 4 (policy 6 has none).
    dispersion = (plan.get("screening_and_ranking") or {}).get("per_candidate_dispersion") or {}
    step_key = str(dispersion.get("step")) if dispersion.get("step") is not None else None
    applied = (((evidence or {}).get("steps") or {}).get(step_key) or {}).get("dispersion_applied") if step_key else None
    if applied:
        dims = sorted(str(d) for d in (dispersion.get("trigger_by_dimensionality") or {}))
        rule = "d3_bj" if (dispersion.get("incar_effect") or {}).get("IVDW") == 12 else "d3_zero"
        damping = "Becke–Johnson damping" if rule == "d3_bj" else "zero damping"
        sentences.append(f"In step {step_key}, candidates whose bonded network was "
                         f"{' or '.join(d + 'D' for d in dims) or 'low-dimensional'} included the DFT-D3 dispersion "
                         f"correction with {damping}{citations.cite(method_references(rule)['cite'])} "
                         f"({applied} of {evidence['steps'][step_key]['records']} step-{step_key} relaxations).")
    sentences.append("The search energies served only to rank candidates and are not reported as final energies.")
    return " ".join(lead + sentences)


def _incar_notes(plan: dict, evidence: dict | None, notes: list[str]) -> None:
    if not evidence or not (evidence.get("archive") or {}).get("available"):
        notes.append("The executed INCARs of the search steps could not be read from the step-evidence archive, "
                     "so they were not compared with the plan.")
        return
    files = plan.get("incar_files") or {}
    for step, row in sorted((evidence.get("steps") or {}).items()):
        expected = (files.get(f"INCAR_{step}") or {}).get("sha256")
        executed = set(row.get("incar_sha256") or {})
        if expected and executed - {expected}:
            notes.append(f"Some executed INCARs of step {step} differ from the frozen plan's INCAR_{step} "
                         f"({sum(v for k, v in row['incar_sha256'].items() if k != expected)} of {row['records']}).")


def _finalists_paragraph(finalists: dict | None, finalist_evidence: dict | None, citations: Citations,
                         notes: list[str]) -> str | None:
    if not finalists or not finalists.get("members"):
        notes.append("No finalists have been selected yet; the finalist statics are not described.")
        return None
    selection = finalists.get("selection") or {}
    dedup = selection.get("deduplication") or {}
    margin = selection.get("energy_margin_mev_per_atom")
    within = f" within {_number(margin)} meV/atom of the lowest search energy per atom" if margin is not None else ""
    if (selection.get("policy_version") or 1) >= 2:
        # Selection policy 2 (Lee Burton, 28 Dec 2026): BMD groups no candidates.
        sentence = ("Every candidate" + within
                    + " (no grouping by BMD; USPEX's fingerprint tolerance was the only duplicate removal)"
                    + " was recalculated as a single point at its search geometry, without a dispersion correction")
    else:
        # Records of selection policy 1 (v1.11.0, feb3628, and earlier): StructureMatcher groups.
        tolerances = dedup.get("tolerances") or {}
        versions = finalists.get("analysis_versions") or {}
        if not versions:
            notes.append("The pymatgen version that selected the finalists was not recorded (selected before "
                         "analysis_versions was kept).")
        core = versions.get("pymatgen-core")
        pymatgen = software_mention("pymatgen", versions.get("pymatgen"), citations, notes,
                                    detail=f"pymatgen-core {core}" if core else None)
        tol = _join([f"{label} {_number(tolerances[key])}" for key, label in
                     (("ltol", "ltol"), ("stol", "stol"), ("angle_tol", "angle_tol")) if key in tolerances])
        sentence = ("Every structurally distinct candidate" + within
                    + f" (duplicates grouped with the StructureMatcher of {pymatgen}" + (f", {tol}" if tol else "") + ")"
                    + " was recalculated as a single point at its search geometry, without a dispersion correction")
    members = finalists["members"]
    finished = [m for m in members if (m.get("outputs") or {}).get("energy_ev_per_atom") is not None]
    settings_phrases = []
    for member in finished:
        evidence = (finalist_evidence or {}).get(member.get("key")) or {}
        stage = next((s for s in evidence.get("stages") or [] if (s.get("vasp") or {}).get("available")), None)
        if stage is None:
            continue
        name = functional(stage)
        parts = []
        if name:
            phrase, rule = FUNCTIONAL_PHRASES[name]
            parts.append(f"{phrase}{citations.cite(method_references(rule)['cite'])}")
        parts += _electronic_settings(stage, citations, notes)
        parts += _treatments(stage, citations, notes)
        settings_phrases.append(_join(parts))
    distinct = list(dict.fromkeys(p for p in settings_phrases if p))
    if distinct:
        sentence += f", using {distinct[0]}"
        if len(distinct) > 1:
            notes.append("The finalist statics did not all run with the same settings; only the first is described.")
    elif finished:
        notes.append("The executed settings of the finalist statics could not be read.")
    sentences = [sentence + "."]
    if len(finished) < len(members):
        notes.append(f"{len(members) - len(finished)} of {len(members)} finalist statics have not finished; the "
                     "reported structure may change.")
    if finished:
        sentences.append("The reported structure is the finalist with the lowest final energy per atom.")
    for member in finished:
        outputs = member["outputs"]
        if outputs.get("dispersion_absent") is False:
            notes.append(f"Finalist {member.get('key')} ran with a dispersion correction.")
        if outputs.get("electronic_converged") is False:
            notes.append(f"The final static of finalist {member.get('key')} did not converge electronically.")
    sentences.append("No search can guarantee that the global minimum was found.")
    return " ".join(sentences)


_ENDED_AS = {"SEARCH_FAILED": "failed", "SEARCH_CANCELLED": "was cancelled", "SEARCH_TIMED_OUT": "reached its walltime"}


def build_search_methods(plan: dict | None, search_evidence: dict | None = None, finalists: dict | None = None,
                         finalist_evidence: dict | None = None, *, search_state: str | None = None) -> dict:
    """The Methods section of one ended structure search.

    ``search_state``: the search's terminal state. A search that did not complete is described as
    such, and the candidates as those USPEX evaluated before it ended (item 31, 28 Dec 2026).

    ``plan``: the frozen plan record. ``search_evidence``: ``search_evidence.collect_search_evidence``.
    ``finalists``: the finalists record (``structure_search_browser_finalists``). ``finalist_evidence``:
    finalist key -> ``evidence.collect_methods_evidence`` of its static.
    """

    if not isinstance(plan, dict) or not plan.get("search"):
        return unavailable_methods(SUBJECT, "The search plan could not be read.")
    citations, notes = Citations(load_registry()), [PROVISIONAL_NOTE]
    first = _search_paragraph(plan, citations, notes)
    if search_state in _ENDED_AS:
        first = (f"{first} The search did not complete: it {_ENDED_AS[search_state]} "
                 f"({search_state}), and the candidates are those USPEX evaluated before it ended.")
    paragraphs = [first]
    ladder = _ladder_paragraph(plan, search_evidence, citations, notes)
    if ladder:
        paragraphs.append(ladder)
    _incar_notes(plan, search_evidence, notes)
    final = _finalists_paragraph(finalists, finalist_evidence, citations, notes)
    if final:
        paragraphs.append(final)
    return finish_methods(SUBJECT, paragraphs, citations, notes)


__all__ = ["PROVISIONAL_NOTE", "STOP_CRITERION", "STOP_CRITERION_SOURCES", "build_search_methods", "composition_kind"]
