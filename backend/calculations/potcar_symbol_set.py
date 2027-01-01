"""Which POTCAR table a calculation uses: one per calculation.

Since BMD standard 3 (v2.0.0) every calculation uses the MP24 POTCAR table
(pymatgen's ``MP24RelaxSet``/``MP24StaticSet``, ``PBE64Base.yaml``; metadata
``potcar_enmax_PBE_64_mp24.json``): the r2SCAN standard's jobs, the HSE06
stages on its geometry, the phonon workflow and the structure search
(``docs/r2scan-standard-spec.md`` section 2.6; Lee Burton, 27 Dec 2026). In
v2.0.0 the one exception was a Custom PBE density of states or band structure
with its PBE precursors (decision D1), on atomate2's table
(``potcar_enmax_PBE_64.json``). Since the PBEsol amendment (spec section
13.2, decision A1, Lee Burton 1 Jan 2027) those chains are PBEsol on the MP24
table too; atomate2's table is read only to rebuild a PBE chain of a record.

A DOS, band structure or phonon stage is always the last stage of a workflow
(``registry._TERMINAL_ANALYSIS_STAGES``), so the last stage alone decides the
table, and every stage of one calculation uses the same POTCAR per element.

History: v1.11.0 and earlier used atomate2's table for every PBE and HSE06
stage; the HSE06 and phonon workflows moved to MP24 with r2SCAN spec PR 7.
"""

from __future__ import annotations

from typing import Any

from backend.calculations.models import StageType, Theory, WorkflowSpec
from backend.calculations.potcar_enmax_metadata import DEFAULT_SYMBOL_SET

MP24_SYMBOL_SET = "mp24"
ATOMATE2_SYMBOL_SET = DEFAULT_SYMBOL_SET

_PBE_ANALYSIS_STAGES = frozenset({StageType.DOS, StageType.BAND_STRUCTURE})


def workflow_potcar_symbol_set(workflow: WorkflowSpec) -> str:
    """``"atomate2"`` for a PBE DOS or band structure chain (records of earlier runs), otherwise ``"mp24"``.

    Since the PBEsol amendment (r2SCAN spec section 13.2, decision A1) the
    Custom chains are PBEsol and read the MP24 table like every new
    calculation; only a PBE chain, which no new calculation contains, is
    rebuilt on atomate2's table.
    """

    stages = list(workflow.stages)
    last = stages[-1] if stages else None
    # bmd-criterion: none - input generation before any VASP run (which POTCAR table); judges no result
    if last is not None and last.stage_type in _PBE_ANALYSIS_STAGES and last.theory is Theory.PBE:
        return ATOMATE2_SYMBOL_SET
    return MP24_SYMBOL_SET


def user_potcar_settings(symbol_set: str) -> dict[str, str]:
    """Generator keyword value that selects ``symbol_set``'s POTCARs (empty for atomate2's own)."""

    # bmd-criterion: none - input generation before any VASP run (which POTCAR table); judges no result
    if symbol_set == ATOMATE2_SYMBOL_SET:
        return {}
    # bmd-criterion: none - refuses an unknown table name, a programming error; judges no result
    if symbol_set != MP24_SYMBOL_SET:
        raise ValueError(f"Unknown POTCAR symbol set: {symbol_set!r}")
    from backend.structure_search.potcar import _mp24_potcar_table

    return dict(_mp24_potcar_table())


def generator_potcar_kwargs(symbol_set: str) -> dict[str, Any]:
    """``{"user_potcar_settings": ...}`` for an atomate2 input-set generator, or nothing."""

    settings = user_potcar_settings(symbol_set)
    return {"user_potcar_settings": settings} if settings else {}


def h_lanthanide_symbols(structure) -> list[str]:
    """MP24 POTCAR symbols of ``structure`` that treat the 4f electrons as valence (``_h``)."""

    from backend.structure_search.potcar import bmd_potcar_symbol

    symbols = []
    for element in structure.composition.elements:
        symbol = bmd_potcar_symbol(str(element.symbol))
        if symbol is not None and symbol.endswith("_h") and symbol not in symbols:
            symbols.append(symbol)
    return symbols


PHONONS_H_LANTHANIDE_CODE = "phonons_h_lanthanide_unsupported"


def reject_phonons_with_h_lanthanides(structure, workflow: WorkflowSpec) -> None:
    """Refuse a phonon workflow whose MP24 POTCARs include an ``_h`` lanthanide.

    A declared exception signed by Lee Burton on 27 Dec 2026 (r2SCAN spec
    section 3): phonons are wholly semi-local without U (PBEsol since spec
    section 13.1), and a semi-local functional without U with the
    4f electrons in the valence is likely to give metallic 4f bands, so such
    phonons are declared unsupported, as +U structures already are. It refuses
    an input before any VASP run; it judges no result.
    """

    if not any(stage.stage_type is StageType.PHONON_FORCES for stage in workflow.stages):
        return
    symbols = h_lanthanide_symbols(structure)
    # bmd-criterion: none - signed exception (r2SCAN spec section 3): refuses an input before any VASP run; judges no result
    if not symbols:
        return
    from backend.calculations.registry import CalculationValidationError

    raise CalculationValidationError(
        (
            "Phonons are not available for this structure: its lanthanide POTCARs ("
            + ", ".join(symbols)
            + ") treat the 4f electrons as valence, and BMD's phonon workflow is PBEsol "
            "without +U, which is likely to give metallic 4f bands and unreliable "
            "frequencies."
        ),
        suggestion=(
            "Phonon calculations are available for structures without the lanthanides "
            "Dy, Er, Ho, Nd, Pm, Pr, Sm, Tb, Tm or Yb."
        ),
        diagnostic={
            "code": PHONONS_H_LANTHANIDE_CODE,
            "policy": "fail_closed",
            "potcar_symbols": symbols,
            "basis": "docs/r2scan-standard-spec.md section 3 (Lee Burton, 27 Dec 2026)",
        },
    )


__all__ = [
    "ATOMATE2_SYMBOL_SET",
    "MP24_SYMBOL_SET",
    "PHONONS_H_LANTHANIDE_CODE",
    "generator_potcar_kwargs",
    "h_lanthanide_symbols",
    "reject_phonons_with_h_lanthanides",
    "user_potcar_settings",
    "workflow_potcar_symbol_set",
]
