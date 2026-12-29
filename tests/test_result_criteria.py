"""Result criteria: register, markers and scan (BMD Lab policy D-035 (6)).

BMD Compute returns VASP's results; only VASP decides. Every criterion of BMD
Compute's own is registered in ``docs/result_criteria.json`` with the decision
that allows it, and its code carries ``# bmd-criterion: <ID>``. These tests
fail when code and register disagree, when a registered threshold changes, and
when the scan finds criterion-shaped code that is neither marked nor in the
register's baseline. See ``tools/result_criteria_scan.py``.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("result_criteria_scan", ROOT / "tools" / "result_criteria_scan.py")
scan_tool = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = scan_tool
_spec.loader.exec_module(scan_tool)


@pytest.fixture(scope="module")
def register():
    return scan_tool.load_register()


@pytest.fixture(scope="module")
def result():
    return scan_tool.scan()


def test_register_schema(register):
    assert register["schema"] == "bmd_compute.result_criteria"
    assert register["schema_version"] == 1
    assert register["policy"]["repository"] == "bmd-lab/bmd-policy"
    assert {"D-035", "D-036"} <= set(register["policy"]["decision_ids"])


def test_markers_and_register_agree(register, result):
    assert scan_tool.consistency_errors(register, result.markers) == []


def test_registered_thresholds_have_their_registered_values(register):
    # A changed threshold fails here until the register changes, and a register change needs the PI's
    # decision ID (D-035 (5)).
    assert scan_tool.constant_errors(register) == []


def test_no_unmarked_criterion_outside_the_baseline(register, result):
    assert scan_tool.baseline_errors(register, result.unmarked) == []


def test_every_d036_item_is_registered(register):
    items = " ".join(c["items"] for c in register["criteria"])
    for item in ("(2)(a)", "(2)(b)", "(2)(c)", "(2)(d)", "(2)(e)", "(3)(a)", "(3)(b)", "(3)(c)", "(3)(d)", "(3)(e)",
                 "(3)(f)"):
        assert f"D-036 {item}" in items or item in items, item


def test_no_structure_grouping_criterion(register):
    # D-036 (3)(e) and (4)(a): BMD Compute adds no structure grouping of finalists.
    for c in register["criteria"]:
        assert "StructureMatcher" not in json.dumps(c.get("constants", {})), c["id"]
    finalists = (ROOT / "backend" / "structure_search" / "finalists.py").read_text(encoding="utf-8")
    assert "StructureMatcher" not in {n.id for n in ast.walk(ast.parse(finalists)) if isinstance(n, ast.Name)}


# ----------------------------------------------------------------------------- the scan itself

def _hits(source: str, path: str = "backend/example.py") -> set[str]:
    tree = ast.parse(source)
    names = scan_tool._verdict_status_names({path: tree})
    return {h.pattern for h in scan_tool.scan_python(path, tree, source.splitlines(), names)}


@pytest.mark.parametrize("source, pattern", [
    ("raise GeometryConvergenceStopped('no')", "P1"),
    ("EXIT_PRESSURE = 124\ndef f():\n    return EXIT_PRESSURE", "P2"),
    ("def f(rc):\n    if rc == 122:\n        return None", "P2"),
    ("withheld = []", "P3"),
    ("def f(p):\n    if p > PRESSURE_LIMIT_KBAR:\n        raise ValueError(p)", "P4"),
    ("def f(e):\n    if e > ENERGY_AGREEMENT_EV:\n        label = 'unconverged'", "P4"),
    ("shown = candidates[:20]", "P5"),
    ("def f(state):\n    if state != 'COMPLETED':\n        return None", "P6"),
    ("subprocess.run(cmd, timeout=60)", "P7"),
    ("path.rename(path.with_suffix('.invalid'))", "P8"),
])
def test_scan_flags_criterion_shapes(source, pattern):
    assert pattern in _hits(source)


@pytest.mark.parametrize("source", [
    "sha = digest[:12]",
    "def f(e):\n    if e > ENERGY_AGREEMENT_EV:\n        log(e)",
    "value = 5",
])
def test_scan_ignores_plain_code(source):
    assert _hits(source) == set()


def test_marker_on_the_line_above_clears_a_hit(tmp_path, monkeypatch):
    lines = ["x = 1", "# bmd-criterion: none - display of a short digest only", "sha = candidates[:12]"]
    markers = scan_tool.read_markers(scan_tool.ROOT / "backend" / "x.py", lines)
    assert [m.ident for m in markers] == ["none"] and len(markers[0].reason) >= 10


def test_exemption_needs_a_reason(register):
    marker = scan_tool.Marker("backend/x.py", 3, "none", "short")
    assert any("needs a reason" in e for e in scan_tool.consistency_errors(register, [marker]))


def _entry(**changes):
    entry = {"id": "RC-900", "decision": "D-036", "items": "D-036 (2)(b)", "allowed_under": "D-035 (4)(f)",
             "files": [], "effect": "filter", "applies_to": "x", "what": "x", "status": "in_force",
             "constants": {"m:X": 5.0}}
    return {**entry, **changes}


def _reg(*entries, baseline=None):
    return {"criteria": list(entries), "scan_baseline": baseline or {}}


def test_pr_check_needs_the_decision_id_for_a_new_criterion():
    head = _reg(_entry())
    assert scan_tool.pr_check(_reg(), head, "Signed: D-036 (2)(b)", [])[0] is True
    assert scan_tool.pr_check(_reg(), head, "approved by the reviewer", [])[0] is False


def test_pr_check_flags_a_threshold_changed_under_the_same_decision():
    listable, notes = scan_tool.pr_check(_reg(_entry()), _reg(_entry(constants={"m:X": 10.0})), "D-036", [])
    assert listable is True and any("same decision" in n for n in notes)


def test_pr_check_allows_removal_without_a_decision():
    listable, notes = scan_tool.pr_check(_reg(_entry()), _reg(), "", [])
    assert listable is True and any("removed" in n for n in notes)


def test_pr_check_refuses_a_growing_baseline():
    base = _reg(baseline={"a.py": {"reason": "r" * 10, "counts": {"P4": 1}}})
    head = _reg(baseline={"a.py": {"reason": "r" * 10, "counts": {"P4": 2}}})
    assert scan_tool.pr_check(base, head, "D-036", [])[0] is False


def test_pr_check_lists_new_exemptions():
    _, notes = scan_tool.pr_check(_reg(), _reg(), "", ["    # bmd-criterion: none - display of a digest prefix"])
    assert any("new exemption" in n for n in notes)


def test_unregistered_marker_fails(register):
    marker = scan_tool.Marker("backend/x.py", 3, "RC-999", "")
    assert any("RC-999 is not in the register" in e for e in scan_tool.consistency_errors(register, [marker]))
