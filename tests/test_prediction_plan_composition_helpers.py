"""Behaviour of the composition helpers of the structure-prediction plan.

``reduce_composition`` and ``formula_text`` were defined twice, identically, in
``backend/structure_search/prediction_plan.py``. The expected values below were
recorded from bmd-compute 97ff61e (with both definitions present) and must not
change when the duplicate is removed.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from backend.structure_search import prediction_plan
from backend.structure_search.prediction_plan import (
    FormulaError,
    formula_text,
    parse_formula,
    reduce_composition,
)


@pytest.mark.parametrize(
    ("composition", "reduced", "text", "reduced_text"),
    [
        ({"Si": 8}, {"Si": 1}, "Si8", "Si"),
        ({"Al": 4, "O": 6}, {"Al": 2, "O": 3}, "Al4O6", "Al2O3"),
        ({"Ti": 1, "O": 2}, {"Ti": 1, "O": 2}, "TiO2", "TiO2"),
        # Element order is kept as entered, never sorted.
        ({"O": 6, "Al": 4}, {"O": 3, "Al": 2}, "O6Al4", "O3Al2"),
        ({"Ga": 2, "As": 2, "In": 4}, {"Ga": 1, "As": 1, "In": 2}, "Ga2As2In4", "GaAsIn2"),
        # Coprime counts are already reduced.
        ({"Si": 7, "O": 13}, {"Si": 7, "O": 13}, "Si7O13", "Si7O13"),
        ({}, {}, "", ""),
    ],
)
def test_reduce_and_format(composition, reduced, text, reduced_text):
    result = reduce_composition(composition)
    assert result == reduced
    assert list(result) == list(reduced)
    assert formula_text(composition) == text
    assert formula_text(result) == reduced_text


def test_raw_helpers_on_zero_counts_unchanged():
    """Zero counts never reach the helpers (parse_formula rejects them); raw behaviour is kept."""

    assert reduce_composition({"Si": 0, "O": 2}) == {"Si": 0, "O": 1}
    assert formula_text({"Si": 0, "O": 2}) == "Si0O2"
    with pytest.raises(ZeroDivisionError):
        reduce_composition({"Si": 0})
    for entered in ("Si0", "Si0O2"):
        with pytest.raises(FormulaError):
            parse_formula(entered)


@pytest.mark.parametrize(
    ("entered", "parsed", "reduced_text"),
    [
        ("Si8", {"Si": 8}, "Si"),
        ("Al4O6", {"Al": 4, "O": 6}, "Al2O3"),
        ("Ba(OH)2", {"Ba": 1, "O": 2, "H": 2}, "BaO2H2"),
        ("Mg3(PO4)2", {"Mg": 3, "P": 2, "O": 8}, "Mg3P2O8"),
        ("SiO2Si", {"Si": 2, "O": 2}, "SiO"),
    ],
)
def test_parse_reduce_format_round_trip(entered, parsed, reduced_text):
    composition = parse_formula(entered)
    assert composition == parsed
    assert formula_text(reduce_composition(composition)) == reduced_text


def test_each_top_level_function_is_defined_once():
    tree = ast.parse(Path(prediction_plan.__file__).read_text(encoding="utf-8"))
    names = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    assert duplicates == []
