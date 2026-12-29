"""Materials Project experimental phases of a chemical system (read-only).

The key comes only from the ``MP_API_KEY`` environment variable (on the BMD VM
it lives in the service's private secrets file). It is never logged, shown,
stored or put in an error message: failures are reported by kind only.

One query per phase diagram: ``summary.search`` over every subsystem with
``theoretical=False`` (experimentally reported phases), plus one cheap,
optional query for the calculation type of the task each structure came from
(provenance only; "not available" if it fails). The MP phases that match the
BMD compound are found by MP's own structure search, ``MPRester.find_structure``
(selection policy 2, ``phase_diagram.selection``).

MP's own material builder chooses each material's structure from its best
calculation, r2SCAN first (emmet ``VASP_STRUCTURE_QUALITY_SCORES``: r2SCAN 5,
SCAN 4, GGA+U 3, GGA 2, PBEsol 1). So the structure MP serves is its
r2SCAN-relaxed one wherever MP has one, and otherwise its GGA(+U) one, which is
what the r2SCAN spec's question 10 recommends; ``structure_functional`` records
which, from the calculation type of the task the structure came from.
"""

from __future__ import annotations

import itertools
import os
from dataclasses import dataclass
from typing import Any, Callable

KEY_ENV = "MP_API_KEY"

NOT_CONFIGURED_MESSAGE = (
    "The Materials Project connection is not configured on this service, so "
    "Phase diagram is unavailable. Nothing was submitted."
)
NOT_CONFIGURED_SUGGESTION = (
    "An administrator must provide MP_API_KEY and install mp-api in the "
    "BMD Compute environment."
)
SUMMARY_FIELDS = [
    "material_id",
    "formula_pretty",
    "structure",
    "energy_above_hull",
    "nsites",
    "symmetry",
]
CALC_TYPE_NOT_AVAILABLE = "not available"


class MaterialsProjectNotConfigured(RuntimeError):
    """MP_API_KEY or mp-api is missing."""

    def __init__(self, missing: str):
        super().__init__(NOT_CONFIGURED_MESSAGE)
        self.missing = missing  # "key" or "mp-api": never the key itself


class MaterialsProjectRequestFailed(RuntimeError):
    """The Materials Project request failed (network, refused key, bad reply)."""

    def __init__(self, kind: str):
        super().__init__(f"The Materials Project request failed ({kind}). Nothing was submitted.")
        self.kind = kind


@dataclass
class Candidate:
    """One experimentally reported MP phase, as served by MP."""

    material_id: str
    formula: str
    structure: Any  # pymatgen Structure (MP-relaxed, used as-is)
    energy_above_hull: float | None
    nsites: int
    spacegroup: str = ""
    calc_type: str = CALC_TYPE_NOT_AVAILABLE

    @property
    def composition_key(self) -> str:
        return self.structure.composition.reduced_formula

    @property
    def elements(self) -> tuple[str, ...]:
        return tuple(sorted(el.symbol for el in self.structure.composition.elements))


def subsystems(elements: tuple[str, ...]) -> list[str]:
    """Every non-empty subsystem as an MP chemsys string ("Au", "Au-Cu", ...)."""

    ordered = sorted(elements)
    return [
        "-".join(combination)
        for size in range(1, len(ordered) + 1)
        for combination in itertools.combinations(ordered, size)
    ]


def configuration_problem(environ=None) -> str | None:
    """``None`` if MP can be queried, else what is missing ("key" or "mp-api")."""

    environ = os.environ if environ is None else environ
    if not str(environ.get(KEY_ENV) or "").strip():
        return "key"
    try:
        import mp_api.client  # noqa: F401
    except Exception:  # noqa: BLE001 - any import failure means unavailable
        return "mp-api"
    return None


def require_configured(environ=None) -> None:
    problem = configuration_problem(environ)
    if problem is not None:
        raise MaterialsProjectNotConfigured(problem)


def _field(document, name, default=None):
    if isinstance(document, dict):
        return document.get(name, default)
    return getattr(document, name, default)


def _spacegroup(document) -> str:
    symmetry = _field(document, "symmetry")
    symbol = _field(symmetry, "symbol") if symmetry is not None else None
    return str(symbol or "")


def _structure(value):
    from pymatgen.core import Structure

    if isinstance(value, Structure):
        return value
    return Structure.from_dict(value)


def _rester():
    from mp_api.client import MPRester

    key = os.environ[KEY_ENV].strip()
    try:
        return MPRester(key, mute_progress_bars=True)
    except TypeError:
        return MPRester(key)


def _mp_api_fetch(elements: tuple[str, ...]) -> dict:
    """The production fetch: one summary search, one optional provenance query."""

    with _rester() as mpr:
        try:
            # mp-api 0.46 deprecates get_database_version() in favour of the
            # db_version attribute; prefer the attribute, fall back for older clients.
            version = getattr(mpr, "db_version", None)
            if version is None:
                version = mpr.get_database_version()
            version = str(version or "")
        except Exception:  # noqa: BLE001 - provenance only
            version = ""
        documents = mpr.materials.summary.search(
            chemsys=subsystems(elements),
            theoretical=False,
            fields=SUMMARY_FIELDS,
        )
        candidates = []
        for document in documents:
            energy = _field(document, "energy_above_hull")
            structure = _structure(_field(document, "structure"))
            candidates.append(
                Candidate(
                    material_id=str(_field(document, "material_id")),
                    formula=str(_field(document, "formula_pretty") or structure.composition.reduced_formula),
                    structure=structure,
                    energy_above_hull=None if energy is None else float(energy),
                    nsites=int(_field(document, "nsites") or len(structure)),
                    spacegroup=_spacegroup(document),
                )
            )
        _add_calc_types(mpr, candidates)
    return {"database_version": version, "candidates": candidates}


def _add_calc_types(mpr, candidates: list[Candidate]) -> None:
    """Calculation type of the task each MP structure came from, if cheaply available."""

    if not candidates:
        return
    try:
        documents = mpr.materials.search(
            material_ids=[candidate.material_id for candidate in candidates],
            fields=["material_id", "origins", "calc_types"],
        )
    except Exception:  # noqa: BLE001 - provenance only, never blocks
        return
    by_id = {}
    for document in documents or []:
        try:
            calc_types = _field(document, "calc_types") or {}
            task_id = None
            for origin in _field(document, "origins") or []:
                if str(_field(origin, "name")) == "structure":
                    task_id = str(_field(origin, "task_id"))
            calc_type = calc_types.get(task_id) if task_id is not None else None
            if calc_type is not None:
                by_id[str(_field(document, "material_id"))] = str(getattr(calc_type, "value", calc_type))
        except Exception:  # noqa: BLE001
            continue
    for candidate in candidates:
        candidate.calc_type = by_id.get(candidate.material_id, CALC_TYPE_NOT_AVAILABLE)


def structure_functional(calc_type: str | None) -> str:
    """The functional of the task MP's structure came from ("r2SCAN", "GGA+U", ...), or "not available".

    MP calculation types read "<run type> <task type>", e.g. "r2SCAN Structure
    Optimization" or "GGA+U Static".
    """

    text = str(calc_type or "").strip()
    if not text or text == CALC_TYPE_NOT_AVAILABLE:
        return CALC_TYPE_NOT_AVAILABLE
    return text.split()[0]


# How mp-api's find_structure configures pymatgen's StructureMatcher, read from its source for the
# pinned version (mp_api/client/routes/materials/materials.py, MaterialsRester.find_structure, tag
# v0.46.5). Recorded as such only for that version; the tolerances are read from mp-api at run time.
FIND_STRUCTURE_MATCHER = {
    "0.46.5": "pymatgen StructureMatcher(primitive_cell=True, scale=True, attempt_supercell=False, "
              "comparator=ElementComparator()), run by mp-api against MP's non-deprecated structures "
              "of the same reduced formula",
}


def _package_version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def _mp_api_find_target(structure) -> dict:
    """The production match: MP's own structure search, every match."""

    from mp_api.client.core.settings import MAPI_CLIENT_SETTINGS

    with _rester() as mpr:
        found = mpr.find_structure(structure, allow_multiple_results=True)
    mp_api_version = _package_version("mp-api")
    return {
        "material_ids": [str(material_id) for material_id in (found if isinstance(found, list) else [found])],
        "method": "mp-api MPRester.find_structure(allow_multiple_results=True)",
        "mp_api_version": mp_api_version,
        "emmet_core_version": _package_version("emmet-core"),
        "tolerances": {
            "ltol": float(MAPI_CLIENT_SETTINGS.LTOL),
            "stol": float(MAPI_CLIENT_SETTINGS.STOL),
            "angle_tol": float(MAPI_CLIENT_SETTINGS.ANGLE_TOL),
        },
        "matcher": FIND_STRUCTURE_MATCHER.get(
            mp_api_version, f"as configured by mp-api {mp_api_version}; not checked by BMD for this version"),
    }


def fetch_target_matches(structure, *, find: Callable | None = None, environ=None) -> dict:
    """The MP phases MP's own structure search matches to ``structure``, with how they were found.

    ``{"material_ids": [...], "method", "mp_api_version", "emmet_core_version", "tolerances",
    "matcher", "statement"}``. Every ID is kept, in MP's order; none is "no MP entry matches".
    Raises like :func:`fetch_experimental_phases`.
    """

    if find is None:
        require_configured(environ)
        find = _mp_api_find_target
    try:
        result = dict(find(structure))
    except (MaterialsProjectNotConfigured, MaterialsProjectRequestFailed):
        raise
    except Exception as exc:  # noqa: BLE001 - classified by kind only
        raise MaterialsProjectRequestFailed(type(exc).__name__) from None
    ids = [str(material_id) for material_id in result.get("material_ids") or []]
    result["material_ids"] = ids
    result["statement"] = (f"MP's structure search matched {', '.join(ids)}" if ids
                           else "no MP entry matches")
    return result


def fetch_experimental_phases(
    elements: tuple[str, ...],
    *,
    fetch: Callable[[tuple[str, ...]], dict] | None = None,
    environ=None,
) -> dict:
    """``{"database_version": str, "candidates": [Candidate, ...]}``.

    Raises ``MaterialsProjectNotConfigured`` or ``MaterialsProjectRequestFailed``;
    neither ever carries the key or the request.
    """

    if fetch is None:
        require_configured(environ)
        fetch = _mp_api_fetch
    try:
        result = fetch(tuple(sorted(elements)))
    except (MaterialsProjectNotConfigured, MaterialsProjectRequestFailed):
        raise
    except Exception as exc:  # noqa: BLE001 - classified by kind only
        raise MaterialsProjectRequestFailed(type(exc).__name__) from None
    return {
        "database_version": str(result.get("database_version") or ""),
        "candidates": list(result.get("candidates") or []),
    }


__all__ = [
    "CALC_TYPE_NOT_AVAILABLE",
    "Candidate",
    "KEY_ENV",
    "MaterialsProjectNotConfigured",
    "MaterialsProjectRequestFailed",
    "NOT_CONFIGURED_MESSAGE",
    "configuration_problem",
    "fetch_experimental_phases",
    "fetch_target_matches",
    "require_configured",
    "structure_functional",
    "subsystems",
]
