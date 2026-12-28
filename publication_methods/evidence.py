"""Execution evidence for the publication Methods text, read from a completed run directory.

Reads, for each stage of the workflow, the settings VASP actually executed (the header of the stage's
``vasprun.xml``: generator, INCAR, k-points, parameters and PAW datasets; never the ionic steps), the
POWER runtime record ``runtime_environment.json``, for band structures the starting cell and the
k-point labels of ``KPOINTS`` (evidence for the band-path convention) and, for phonons, the header, supercell and
displacements of ``phonopy.yaml`` and the header of one displacement force calculation.

Standard library only and self-contained: ``publication_methods.context`` sends this file's source to
POWER as one read-only command, which prints the evidence in sections (one for the run and one for
each stage), so it also runs for runs prepared before it existed. Nothing is written. A file
that is missing or unreadable is reported in the evidence, never replaced by an assumed value.
"""

import gzip as _methods_gzip
import json as _methods_json
import math as _methods_math
import os as _methods_os
import re as _methods_re
import xml.etree.ElementTree as _methods_et

METHODS_EVIDENCE_SCHEMA = "bmd_compute.methods_evidence"
METHODS_EVIDENCE_SCHEMA_VERSION = 1
METHODS_PHONON_FORCE_DIR = _methods_re.compile(r"^phonon_static_(\d+)_of_(\d+)$")
METHODS_PHONON_SEARCH_DEPTH = 3
METHODS_MAX_TEXT = 200


def _methods_text(value):
    return None if value is None else str(value).strip()[:METHODS_MAX_TEXT]


def _methods_value(element):
    """A vasprun ``<i>``/``<v>`` value in its declared type."""

    kind = element.get("type")
    text = (element.text or "").strip()
    if element.tag == "v":
        parts = text.split()
        if kind == "int":
            return [int(p) for p in parts]
        if kind == "logical":
            return [p == "T" for p in parts]
        if kind == "string":
            return text
        return [float(p) for p in parts]
    if kind == "int":
        return int(text)
    if kind == "logical":
        return text in ("T", ".TRUE.", "true", "True")
    if kind == "string":
        return text
    try:
        return float(text)
    except ValueError:
        return text


def methods_vasprun_header(path, with_structure=False):
    """The executed settings in a ``vasprun.xml``, up to (not including) the first ionic step.

    ``with_structure``: also the starting cell VASP was given (``initialpos``: lattice vectors in Å,
    fractional coordinates and the species of every site), which precedes the first ionic step.
    """

    evidence = {"source": "vasprun.xml", "available": False}
    if path and not _methods_os.path.isfile(path) and _methods_os.path.isfile(path + ".gz"):
        path = path + ".gz"
    if not path or not _methods_os.path.isfile(path):
        evidence["problem"] = "vasprun.xml was not found"
        return evidence
    generator, incar, parameters, kpoints, potcars = {}, {}, {}, {}, []
    species, basis, positions = [], [], []
    tags, names = [], []
    source = None
    try:
        source = _methods_gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")
        for event, element in _methods_et.iterparse(source, events=("start", "end")):
            if event == "start":
                if element.tag == "calculation":
                    break
                tags.append(element.tag)
                names.append(element.get("name"))
                continue
            tags.pop()
            names.pop()
            parent = tags[-1] if tags else None
            name = element.get("name")
            if with_structure and element.tag == "v" and not name and parent == "varray" and \
                    names[-1] in ("basis", "positions") and _methods_initial_structure(tags, names):
                values = [_methods_float(x) for x in (element.text or "").split()]
                if len(values) == 3 and None not in values:
                    (basis if names[-1] == "basis" else positions).append(values)
            elif element.tag in ("i", "v") and name:
                if parent == "generator":
                    generator[name] = _methods_text(element.text)
                elif parent == "incar":
                    incar[name] = _methods_value(element)
                elif "parameters" in tags:
                    parameters.setdefault(name, _methods_value(element))
                elif parent == "generation":
                    kpoints[name] = _methods_value(element)
            elif element.tag == "generation" and parent == "kpoints":
                kpoints["style"] = _methods_text(element.get("param"))
            elif element.tag == "rc" and "atomtypes" in names:
                cells = [(c.text or "").strip() for c in element.findall("c")]
                if len(cells) >= 5:
                    potcars.append({"element": cells[1], "titel": " ".join(cells[4].split())})
            elif with_structure and element.tag == "rc" and "atoms" in names and "atominfo" in tags:
                cells = [(c.text or "").strip() for c in element.findall("c")]
                if cells and cells[0]:
                    species.append(_methods_text(cells[0]))
            elif element.tag == "kpoints" and parent == "modeling":
                kpoints.setdefault("style", "explicit")
                kpoints["count"] = len(element.findall("./varray[@name='kpointlist']/v"))
                weights = [(v.text or "").strip() for v in element.findall("./varray[@name='weights']/v")]
                kpoints["zero_weight_count"] = sum(1 for w in weights if _methods_float(w) == 0.0)
            if element.tag in ("incar", "generator", "atominfo", "kpoints", "structure"):
                element.clear()
    except (OSError, EOFError, _methods_et.ParseError, ValueError) as exc:
        evidence["problem"] = f"vasprun.xml could not be read: {type(exc).__name__}"
        return evidence
    finally:
        if source is not None:
            source.close()
    evidence.update(
        available=bool(generator or incar or parameters),
        generator=generator,
        incar=incar,
        parameters={key: parameters[key] for key in sorted(parameters) if key in METHODS_PARAMETERS},
        kpoints=kpoints,
        potcars=potcars,
    )
    if with_structure:
        complete = len(basis) == 3 and species and len(positions) == len(species)
        evidence["initial_structure"] = (
            {"available": True, "lattice": basis, "species": species, "frac_coords": positions} if complete
            else {"available": False, "problem": "the starting cell was not found in vasprun.xml"})
    return evidence


def _methods_initial_structure(tags, names):
    """Whether the element being read is inside ``<structure name="initialpos">``."""

    return any(tag == "structure" and name == "initialpos" for tag, name in zip(tags, names))


METHODS_KPOINTS_MAX_BYTES = 4 * 1024 * 1024
METHODS_MAX_LABELS = 200


def methods_kpoints_labels(stage_dir):
    """The k-point labels written in a stage's ``KPOINTS`` (or ``KPOINTS.gz``), as pymatgen writes them.

    Line mode: ``kx ky kz ! label``. Explicit lists with labels (HSE06 zero-weight paths):
    ``kx ky kz weight label``; points pymatgen leaves unlabelled (``None`` or empty) are skipped.
    """

    evidence = {"source": "KPOINTS", "available": False}
    path = _methods_os.path.join(stage_dir, "KPOINTS")
    if not _methods_os.path.isfile(path) and _methods_os.path.isfile(path + ".gz"):
        path = path + ".gz"
    if not stage_dir or not _methods_os.path.isfile(path):
        evidence["problem"] = "KPOINTS was not found"
        return evidence
    try:
        opener = _methods_gzip.open if path.endswith(".gz") else open
        with opener(path, "rb") as handle:
            data = handle.read(METHODS_KPOINTS_MAX_BYTES + 1)
        if len(data) > METHODS_KPOINTS_MAX_BYTES:
            evidence["problem"] = "KPOINTS is unexpectedly large"
            return evidence
        lines = data.decode("utf-8", errors="replace").splitlines()
    except (OSError, EOFError) as exc:
        evidence["problem"] = f"KPOINTS could not be read: {type(exc).__name__}"
        return evidence
    style = lines[2].strip().lower()[:1] if len(lines) > 2 else ""
    labels = set()
    for line in lines[3:]:
        if "!" in line:
            label = line.split("!", 1)[1].strip()
        else:
            tokens = line.split()
            if len(tokens) < 5 or any(_methods_float(t) is None for t in tokens[:4]):
                continue
            label = tokens[4]
        if label and label != "None":
            labels.add(_methods_text(label))
    evidence.update(available=bool(labels), style="line" if style == "l" else "explicit",
                    labels=sorted(labels)[:METHODS_MAX_LABELS])
    if not labels:
        evidence["problem"] = "KPOINTS has no k-point labels"
    return evidence


# Only the settings the Methods text describes; the full INCAR stays in the run directory.
METHODS_PARAMETERS = frozenset({
    "ENCUT", "EDIFF", "EDIFFG", "IBRION", "ISIF", "NSW", "ISMEAR", "SIGMA", "ISPIN", "LSORBIT", "LNONCOLLINEAR",
    "GGA", "METAGGA", "LHFCALC", "HFSCREEN", "AEXX", "IVDW", "LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ",
    "ICHARG", "PREC", "LREAL", "LASPH", "ALGO", "NELM", "KSPACING", "VDW_S6", "VDW_S8", "VDW_A1", "VDW_A2",
})


def methods_phonopy_yaml_evidence(path):
    """Phonopy version, symmetry tolerance, supercell matrix, cell sizes and displacements of ``phonopy.yaml``."""

    evidence = {"source": "phonopy.yaml", "available": False}
    if not path or not _methods_os.path.isfile(path):
        evidence["problem"] = "phonopy.yaml was not found"
        return evidence
    version = tolerance = None
    matrix, section, counts, displacements, lattice, unit_lattice = [], None, {}, [], {}, {}
    lattice_row = _methods_re.compile(r"^-\s*\[([^\]]*)\]\s*#\s*([abc])\s*$")
    try:
        with open(path, encoding="utf-8") as handle:
            for raw in handle:
                line = raw.rstrip("\n")
                stripped = line.strip()
                if not line.startswith(" ") and stripped.endswith(":"):
                    section = stripped[:-1]
                    continue
                if not line.startswith(" ") and ":" in stripped and not stripped.startswith("-"):
                    section = stripped.split(":", 1)[0]
                if section == "phonopy" and stripped.startswith("version:"):
                    version = stripped.split(":", 1)[1].strip().strip('"')
                elif section == "phonopy" and stripped.startswith("symmetry_tolerance:"):
                    tolerance = _methods_float(stripped.split(":", 1)[1])
                elif section == "supercell_matrix" and stripped.startswith("- ["):
                    matrix.append([int(x) for x in stripped[3:].rstrip("]").split(",")])
                elif section in ("supercell", "unit_cell") and lattice_row.match(stripped):
                    row = lattice_row.match(stripped)
                    values = [_methods_float(x) for x in row.group(1).split(",")]
                    if len(values) == 3 and None not in values:
                        (lattice if section == "supercell" else unit_lattice)[row.group(2)] = values
                elif section in ("unit_cell", "primitive_cell", "supercell") and stripped.startswith("- symbol:"):
                    counts[section] = counts.get(section, 0) + 1
                elif section == "displacements" and stripped.startswith("["):
                    values = [_methods_float(x) for x in stripped.strip("[] ").split(",")]
                    if len(values) == 3 and None not in values:
                        displacements.append(_methods_math.sqrt(sum(v * v for v in values)))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        evidence["problem"] = f"phonopy.yaml could not be read: {type(exc).__name__}"
        return evidence
    evidence.update(
        available=version is not None,
        version=version,
        symmetry_tolerance=tolerance,
        supercell_matrix=matrix if len(matrix) == 3 and all(len(r) == 3 for r in matrix) else None,
        atoms=counts,
        displacement_count=len(displacements) or None,
        displacement_amplitudes_angstrom=sorted({round(d, 6) for d in displacements}) or None,
        supercell_lattice=methods_lattice_parameters(lattice),
        unit_cell_lattice=methods_lattice_parameters(unit_lattice),
    )
    return evidence


def methods_lattice_parameters(vectors):
    """Lengths (Å) and angles (degrees) of the a, b, c lattice vectors, or None."""

    if set(vectors) != {"a", "b", "c"}:
        return None
    a, b, c = vectors["a"], vectors["b"], vectors["c"]

    def norm(v):
        return _methods_math.sqrt(sum(x * x for x in v))

    def angle(u, v):
        cosine = sum(x * y for x, y in zip(u, v)) / (norm(u) * norm(v))
        return _methods_math.degrees(_methods_math.acos(max(-1.0, min(1.0, cosine))))

    if min(norm(a), norm(b), norm(c)) <= 0:
        return None
    return {"a": round(norm(a), 6), "b": round(norm(b), 6), "c": round(norm(c), 6),
            "alpha": round(angle(b, c), 4), "beta": round(angle(a, c), 4), "gamma": round(angle(a, b), 4)}


def _methods_float(text):
    try:
        value = float(str(text).strip())
    except ValueError:
        return None
    return value if _methods_math.isfinite(value) else None


def methods_phonon_dos_evidence(path):
    """The integration method Phonopy names in the first line of ``phonon_dos.yaml``."""

    evidence = {"source": "phonon_dos.yaml", "available": False}
    try:
        with open(path, encoding="utf-8") as handle:
            first = handle.readline().strip()
    except (OSError, UnicodeDecodeError, TypeError) as exc:
        evidence["problem"] = f"phonon_dos.yaml could not be read: {type(exc).__name__}"
        return evidence
    if first.startswith("#"):
        evidence.update(available=True, method=_methods_text(first.lstrip("# ")))
    return evidence


def methods_runtime_evidence(path):
    """Package versions installed on POWER at execution (``runtime_environment.json``)."""

    evidence = {"source": "runtime_environment.json", "available": False}
    if not path or not _methods_os.path.isfile(path):
        evidence["problem"] = "runtime_environment.json was not found"
        return evidence
    try:
        with open(path, encoding="utf-8") as handle:
            record = _methods_json.load(handle)
    except (OSError, ValueError) as exc:
        evidence["problem"] = f"runtime_environment.json could not be read: {type(exc).__name__}"
        return evidence
    if not isinstance(record, dict) or not isinstance(record.get("runtime_packages"), dict):
        evidence["problem"] = "runtime_environment.json has no runtime_packages"
        return evidence
    packages = {}
    for key in ("supporting_packages", "runtime_packages"):  # parity-critical versions take precedence
        block = record.get(key)
        if isinstance(block, dict):
            packages.update({str(k): _methods_text(v) for k, v in block.items() if isinstance(v, str)})
    python = record.get("python") if isinstance(record.get("python"), dict) else {}
    evidence.update(
        available=True,
        status=_methods_text(record.get("status")),
        packages=dict(sorted(packages.items())),
        python=_methods_text(python.get("version")),
    )
    return evidence


def methods_phonon_force_vasprun(stage_dir):
    """``vasprun.xml`` of the first displacement force calculation under a phonon stage, and the count."""

    found = []
    base_depth = stage_dir.rstrip("/").count("/")
    for root, dirs, files in _methods_os.walk(stage_dir):
        depth = root.rstrip("/").count("/") - base_depth
        if depth >= METHODS_PHONON_SEARCH_DEPTH:
            dirs[:] = []
        match = METHODS_PHONON_FORCE_DIR.match(_methods_os.path.basename(root))
        if match and "vasprun.xml" in files:
            found.append((int(match.group(1)), int(match.group(2)), _methods_os.path.join(root, "vasprun.xml")))
    found.sort()
    return (found[0][2] if found else None), len(found), ({total for _, total, _ in found} if found else set())


def methods_stage_evidence(stage):
    """The Methods evidence of one stage (index, stage_type, theory, modifiers, dir). Never raises for
    missing or unreadable files."""

    entry = {key: stage.get(key) for key in ("index", "stage_type", "theory", "modifiers")}
    directory = str(stage.get("dir") or "")
    if stage.get("stage_type") == "phonon_forces":
        path, count, totals = methods_phonon_force_vasprun(directory) if directory else (None, 0, set())
        entry["vasp"] = methods_vasprun_header(path) if path else {"available": False,
                                                           "problem": "no displacement force calculation found"}
        entry["force_calculations"] = count
        entry["force_calculations_declared"] = sorted(totals)
    elif stage.get("stage_type") == "band_structure":
        entry["vasp"] = methods_vasprun_header(_methods_os.path.join(directory, "vasprun.xml"), with_structure=True)
        entry["kpoints_labels"] = methods_kpoints_labels(directory) if directory else \
            {"source": "KPOINTS", "available": False, "problem": "no stage directory"}
    else:
        entry["vasp"] = methods_vasprun_header(_methods_os.path.join(directory, "vasprun.xml"))
    return entry


def methods_run_evidence(context):
    """The Methods evidence of the run itself: schema, runtime record and Phonopy outputs (no stages)."""

    run_dir = str(context.get("run_dir") or "")
    evidence = {
        "schema": METHODS_EVIDENCE_SCHEMA,
        "schema_version": METHODS_EVIDENCE_SCHEMA_VERSION,
        "runtime": methods_runtime_evidence(_methods_os.path.join(run_dir, "runtime_environment.json")) if run_dir else
        {"available": False, "problem": "no run directory"},
    }
    if context.get("phonopy_yaml"):
        evidence["phonopy"] = methods_phonopy_yaml_evidence(context["phonopy_yaml"])
    if context.get("phonon_dos"):
        evidence["phonon_dos"] = methods_phonon_dos_evidence(context["phonon_dos"])
    return evidence


def collect_methods_evidence(context):
    """The Methods evidence of one run. ``context``: ``run_dir``, ``stages`` (index, stage_type, theory,
    modifiers, dir) and optionally ``phonopy_yaml``. Never raises for missing or unreadable files."""

    evidence = methods_run_evidence(context)
    evidence["stages"] = [methods_stage_evidence(stage) for stage in context.get("stages") or []]
    return evidence


def methods_emit_section(name, payload, start, end):
    """Print one section of evidence and flush it, so that each reaches the reader as it is ready."""

    print(start + " " + name)
    print(_methods_json.dumps(payload, separators=(",", ":"), allow_nan=False))
    print(end, flush=True)


def methods_evidence_section_names(context, prefix=""):
    return [prefix + "run"] + [prefix + "stage:" + str(stage.get("index")) for stage in context.get("stages") or []]


def methods_emit_evidence_sections(context, start, end, prefix=""):
    """The evidence of one run: one section for the run and one for each stage (item 31: no cap on the
    collector's output; the reader waits only while sections keep arriving)."""

    methods_emit_section(prefix + "run", methods_run_evidence(context), start, end)
    for stage in context.get("stages") or []:
        methods_emit_section(prefix + "stage:" + str(stage.get("index")), methods_stage_evidence(stage), start, end)
