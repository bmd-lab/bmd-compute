"""Result-criteria register checks and scan (BMD Lab policy D-035 (6)).

BMD Compute returns VASP's results; only VASP decides (D-035). The rules by
which BMD Compute itself refuses, fails, aborts, cancels, times out, withholds,
hides, truncates, filters or labels a result or a search candidate are listed in
``docs/result_criteria.json``, each with the decision that allows it, and every
code site that applies one carries a marker on its line or the line above:

    # bmd-criterion: RC-007              (Python, shell)
    {# bmd-criterion: RC-007 #}          (Jinja / HTML)
    // bmd-criterion: RC-007             (JavaScript in templates)

A site that the scan below flags but that is not a criterion carries
``bmd-criterion: none - <reason>`` (an em dash or a hyphen; the reason has at
least 10 characters).

Two kinds of check:

* Consistency (exact): markers and register agree, decision IDs exist,
  registered constants have the registered values.
* Scan (heuristic, a tripwire, not a proof): patterns P1-P8 of the design note
  flag code shaped like a criterion. An unmarked hit fails unless the register's
  ``scan_baseline`` lists it for that file, with a reason. The baseline is the
  work still to do on main; it may only shrink, and a stale count fails too.

What the scan cannot see is listed in the register's ``scan_limits``.

Run ``python tools/result_criteria_scan.py`` for the report the local gate
posts; ``--baseline`` prints the counts to paste into the register.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTER = ROOT / "docs" / "result_criteria.json"

PY_ROOTS = ("backend", "compute_api", "phase_diagram", "publication_methods")
PY_FILES = ("main.py",)
SHELL_GLOB = "backend/structure_search/bridge/*.sh"
TEMPLATE_GLOB = "templates/*.html"

MARKER = re.compile(r"bmd-criterion:\s*(RC-\d{3}|none)\b\s*(?:[—–-]+\s*)?(.*?)\s*(?:#\}|\*/|-->)?\s*$")
EFFECTS = {"refuse_submission", "fail", "abort", "cancel", "timeout", "withhold", "hide", "truncate", "filter",
           "label"}
STATUSES = {"in_force", "pending"}

# P1: exception classes named like a verdict.
VERDICT_EXCEPTION = re.compile(r"(Stopped|Refused|Withheld|Rejected)(Error)?$")
# P2: BMD's own exit statuses for a step or job.
VERDICT_STATUSES = range(121, 127)
# P3: withholding by name.
WITHHOLD = re.compile(r"withh(old|eld)", re.I)
# P4: threshold-like constant names (wider than THRESHOLD/CUTOFF/LIMIT: at main 9ff474c those
# three suffixes matched no constant at all).
THRESHOLD_NAME = re.compile(
    r"^_?[A-Z][A-Z0-9_]*(THRESHOLD|CUTOFF|LIMIT|TOLERANCE|TIMEOUT|MAX|MIN|CAP|AGREEMENT|MARGIN|"
    r"_S|_EV|_MEV|_THZ|_KBAR|_MUB|_BYTES|_GB|_PERCENT)[A-Z0-9_]*$")
# P5: truncation of something a user would see.
TRUNCATED_VALUE = re.compile(r"candidate|result|individual|entr|row|stage|correction|qpoint|finalist|structure",
                             re.I)
# P6: job-state gating.
STATE_LITERALS = {"COMPLETED", "SUCCESS", "SEARCH_COMPLETED", "0:0"}
# P8: renaming or removing outputs on a verdict.
VERDICT_PATH = re.compile(r"invalid|rejected|withheld", re.I)

PATTERNS = {
    "P1": "raises a verdict exception (*Stopped/Refused/Withheld/Rejected)",
    "P2": "exit status 121-126",
    "P3": "withhold/withheld",
    "P4": "threshold constant in a comparison that drops, stops or labels",
    "P5": "[:N] truncation",
    "P6": "job-state gating",
    "P7": "time limit or kill",
    "P8": "renames or removes output on a verdict",
}


@dataclass(frozen=True)
class Hit:
    path: str
    line: int
    pattern: str
    text: str


@dataclass(frozen=True)
class Marker:
    path: str
    line: int
    ident: str
    reason: str


def scanned_files() -> list[Path]:
    files: list[Path] = []
    for root in PY_ROOTS:
        files += sorted(p for p in (ROOT / root).rglob("*.py") if "tests" not in p.relative_to(ROOT).parts)
    files += [ROOT / name for name in PY_FILES if (ROOT / name).exists()]
    files += sorted(ROOT.glob(SHELL_GLOB))
    files += sorted(ROOT.glob(TEMPLATE_GLOB))
    return files


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def read_markers(path: Path, lines: list[str]) -> list[Marker]:
    out = []
    for number, line in enumerate(lines, start=1):
        if "bmd-criterion:" not in line:
            continue
        m = MARKER.search(line)
        out.append(Marker(rel(path), number, m.group(1) if m else "malformed", (m.group(2) if m else line).strip()))
    return out


# ----------------------------------------------------------------------------- Python scan

def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _name(node.func)
    return ""


def _drops_or_labels(body: list[ast.stmt]) -> bool:
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, (ast.Raise, ast.Continue, ast.Break, ast.Delete)):
                return True
            if isinstance(node, ast.Return):
                v = node.value
                if v is None or (isinstance(v, ast.Constant) and v.value in (None, False, "")) or (
                        isinstance(v, (ast.List, ast.Tuple, ast.Dict, ast.Set)) and not getattr(v, "elts", None)
                        and not getattr(v, "keys", None)):
                    return True
            if isinstance(node, ast.Call) and _name(node) in {"pop", "remove", "discard", "exit", "kill"}:
                return True
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, str) and node.value.value:
                return True
    return False


def _verdict_status_names(trees: dict[str, ast.Module]) -> set[str]:
    names = set()
    for tree in trees.values():
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(
                node, ast.AnnAssign) else []
            value = getattr(node, "value", None)
            if isinstance(value, ast.Constant) and type(value.value) is int and value.value in VERDICT_STATUSES:
                names |= {t.id for t in targets if isinstance(t, ast.Name)}
    return names


def scan_python(path: str, tree: ast.Module, lines: list[str], status_names: set[str]) -> list[Hit]:
    hits: list[Hit] = []

    def hit(node: ast.AST, pattern: str) -> None:
        line = getattr(node, "lineno", 1)
        hits.append(Hit(path, line, pattern, lines[line - 1].strip() if line <= len(lines) else ""))

    for node in ast.walk(tree):
        # P1
        if isinstance(node, ast.Raise) and node.exc is not None and VERDICT_EXCEPTION.search(_name(node.exc)):
            hit(node, "P1")
        # P2: names bound to 121-126, their uses, and bare literals in exits, returns and comparisons
        if isinstance(node, ast.Name) and node.id in status_names:
            hit(node, "P2")
        elif isinstance(node, ast.Attribute) and node.attr in status_names:
            hit(node, "P2")
        elif isinstance(node, (ast.Return, ast.Compare, ast.Call)):
            consts = [n for n in ast.iter_child_nodes(node) if isinstance(n, ast.Constant)]
            if isinstance(node, ast.Compare):
                consts += [c for c in node.comparators if isinstance(c, ast.Constant)]
            if isinstance(node, ast.Call):
                consts = [a for a in node.args if isinstance(a, ast.Constant)] if _name(node) == "exit" else []
            if any(type(c.value) is int and c.value in VERDICT_STATUSES for c in consts):
                hit(node, "P2")
        # P3
        ident = (node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute)
                 else node.arg if isinstance(node, ast.arg)
                 else node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else None)
        if ident and WITHHOLD.search(ident):
            hit(node, "P3")
        if isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str) and WITHHOLD.search(key.value):
                    hit(key, "P3")
        # P4 and P6: comparisons that decide a branch which drops, stops or labels
        tests: list[tuple[ast.AST, list[ast.stmt]]] = []
        if isinstance(node, ast.If):
            tests.append((node.test, node.body + node.orelse))
        elif isinstance(node, ast.While):
            tests.append((node.test, node.body))
        elif isinstance(node, ast.IfExp):
            tests.append((node.test, [ast.Expr(node.body), ast.Expr(node.orelse)]))
        elif isinstance(node, ast.comprehension):
            tests += [(cond, [ast.Continue()]) for cond in node.ifs]
        for test, body in tests:
            compares = [n for n in ast.walk(test) if isinstance(n, ast.Compare)]
            operands = [o for c in compares for o in [c.left, *c.comparators]]
            if any(THRESHOLD_NAME.match(_name(o) or "") for o in operands if isinstance(o, (ast.Name, ast.Attribute))) \
                    and _drops_or_labels(body):
                hit(test, "P4")
            if any(isinstance(o, ast.Constant) and o.value in STATE_LITERALS for o in operands) \
                    or any(isinstance(o, ast.Attribute) and o.attr in STATE_LITERALS for o in operands):
                if _drops_or_labels(body):
                    hit(test, "P6")
        # P5
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            s = node.slice
            upper = s.upper
            if s.lower is None and s.step is None and upper is not None and (
                    (isinstance(upper, ast.Constant) and type(upper.value) is int and upper.value > 0)
                    or (isinstance(upper, (ast.Name, ast.Attribute)) and (
                        _name(upper).isupper() or re.search(r"max|limit", _name(upper), re.I)))):
                if TRUNCATED_VALUE.search(ast.unparse(node.value)):
                    hit(node, "P5")
        if isinstance(node, ast.Call) and _name(node) == "islice":
            hit(node, "P5")
        # P7
        if isinstance(node, ast.Call):
            if any(k.arg in {"timeout", "timeout_s", "timeout_seconds"} for k in node.keywords):
                hit(node, "P7")
            elif _name(node) in {"alarm", "kill", "killpg"}:
                hit(node, "P7")
        if isinstance(node, (ast.Name, ast.Attribute)) and _name(node) in {"SIGKILL", "SIGTERM"}:
            hit(node, "P7")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.match(r"^scancel\b", node.value):
            hit(node, "P7")
        # P8
        if isinstance(node, ast.Call) and _name(node) in {"rename", "replace", "unlink", "remove"} and isinstance(
                node.func, ast.Attribute):
            text = ast.unparse(node)
            if VERDICT_PATH.search(text) or "WITHHELD" in text:
                hit(node, "P8")
    return hits


# ----------------------------------------------------------------------------- shell and template scan

SHELL_PATTERNS = [
    ("P2", re.compile(r"\bexit\s+12[1-6]\b|\bEXIT_\w+=12[1-6]\b")),
    ("P3", WITHHOLD),
    ("P7", re.compile(r"(^|[;&|(]\s*)(timeout\s+\d|kill\b|scancel\b)")),
    ("P8", re.compile(r"\bmv\b.*(invalid|rejected|withheld)", re.I)),
]
TEMPLATE_PATTERNS = [
    ("P3", WITHHOLD),
    ("P5", re.compile(r"\[:\s*\d+\s*\]|\.slice\(\s*0\s*,\s*\d+\s*\)")),
]


def scan_text(path: str, lines: list[str], patterns, status_names: set[str]) -> list[Hit]:
    hits = []
    uses = re.compile(r"\$\{?(" + "|".join(sorted(status_names)) + r")\b") if status_names else None
    for number, line in enumerate(lines, start=1):
        if line.lstrip().startswith("#") and path.endswith(".sh"):
            continue
        for pattern, rx in patterns:
            if rx.search(line):
                hits.append(Hit(path, number, pattern, line.strip()))
        if uses and path.endswith(".sh") and uses.search(line):
            hits.append(Hit(path, number, "P2", line.strip()))
    return hits


# ----------------------------------------------------------------------------- driver

@dataclass
class ScanResult:
    hits: list[Hit]
    markers: list[Marker]
    unmarked: list[Hit]


def scan() -> ScanResult:
    files = scanned_files()
    texts = {rel(p): p.read_text(encoding="utf-8") for p in files}
    trees = {name: ast.parse(text, filename=name) for name, text in texts.items() if name.endswith(".py")}
    py_status = _verdict_status_names(trees)
    sh_status = set()
    for name, text in texts.items():
        if name.endswith(".sh"):
            sh_status |= set(re.findall(r"^\s*(EXIT_\w+)=12[1-6]\b", text, re.M))
    hits: list[Hit] = []
    markers: list[Marker] = []
    for name, text in texts.items():
        lines = text.splitlines()
        markers += read_markers(ROOT / name, lines)
        if name.endswith(".py"):
            hits += scan_python(name, trees[name], lines, py_status)
        elif name.endswith(".sh"):
            hits += scan_text(name, lines, SHELL_PATTERNS, sh_status)
        else:
            hits += scan_text(name, lines, TEMPLATE_PATTERNS, set())
    hits = sorted(set(hits), key=lambda h: (h.path, h.line, h.pattern))
    marked = {(m.path, m.line) for m in markers}
    unmarked = [h for h in hits if (h.path, h.line) not in marked and (h.path, h.line - 1) not in marked]
    return ScanResult(hits, markers, unmarked)


def load_register() -> dict:
    return json.loads(REGISTER.read_text(encoding="utf-8"))


def baseline_counts(unmarked: list[Hit]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = {}
    for h in unmarked:
        counts.setdefault(h.path, Counter())[h.pattern] += 1
    return {path: dict(sorted(c.items())) for path, c in sorted(counts.items())}


def resolve_constant(dotted: str):
    module, _, name = dotted.partition(":")
    return getattr(importlib.import_module(module), name)


def consistency_errors(register: dict, markers: list[Marker]) -> list[str]:
    errors: list[str] = []
    criteria = register.get("criteria", [])
    retired = {r["id"] for r in register.get("retired", [])}
    decisions = set(register["policy"]["decision_ids"])
    ids = [c["id"] for c in criteria]
    for ident, n in Counter(ids + sorted(retired)).items():
        if n > 1:
            errors.append(f"{ident} is listed more than once (criteria and retired IDs are never reused)")
    by_id = {c["id"]: c for c in criteria}
    for c in criteria:
        where = c.get("id", "?")
        for field in ("id", "decision", "items", "allowed_under", "files", "effect", "applies_to", "what", "status"):
            if not c.get(field):
                errors.append(f"{where}: missing {field}")
        if not re.fullmatch(r"RC-\d{3}", c.get("id", "")):
            errors.append(f"{where}: ID must be RC-NNN")
        if c.get("decision") not in decisions:
            errors.append(f"{where}: decision {c.get('decision')} is not a released bmd-policy decision")
        if c.get("effect") not in EFFECTS:
            errors.append(f"{where}: effect {c.get('effect')!r} is not one of {sorted(EFFECTS)}")
        if c.get("status") not in STATUSES:
            errors.append(f"{where}: status must be one of {sorted(STATUSES)}")
        if c.get("status") == "pending" and not c.get("pending_change"):
            errors.append(f"{where}: a pending entry names the change it waits for (pending_change)")
        for f in c.get("files", []):
            if not (ROOT / f).is_file():
                errors.append(f"{where}: file {f} does not exist")
    for m in markers:
        if m.ident == "malformed":
            errors.append(f"{m.path}:{m.line}: malformed marker")
        elif m.ident == "none":
            if len(m.reason) < 10:
                errors.append(f"{m.path}:{m.line}: 'bmd-criterion: none' needs a reason of at least 10 characters")
        elif m.ident in retired:
            errors.append(f"{m.path}:{m.line}: {m.ident} is retired")
        elif m.ident not in by_id:
            errors.append(f"{m.path}:{m.line}: {m.ident} is not in the register")
        elif m.path not in by_id[m.ident]["files"]:
            errors.append(f"{m.path}:{m.line}: {m.ident} is not registered for this file")
    marked = {m.ident for m in markers}
    for c in criteria:
        if c.get("status") == "in_force" and c["id"] not in marked:
            errors.append(f"{c['id']}: registered but no code site carries its marker")
    return errors


def constant_errors(register: dict) -> list[str]:
    errors = []
    for c in register.get("criteria", []):
        for dotted, value in (c.get("constants") or {}).items():
            try:
                actual = resolve_constant(dotted)
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                errors.append(f"{c['id']}: constant {dotted} does not import ({type(exc).__name__}: {exc})")
                continue
            if actual != value:
                errors.append(f"{c['id']}: {dotted} is {actual!r}, the register says {value!r}")
    return errors


def baseline_errors(register: dict, unmarked: list[Hit]) -> list[str]:
    errors = []
    allowed = {path: entry["counts"] for path, entry in register.get("scan_baseline", {}).items()}
    for path, entry in register.get("scan_baseline", {}).items():
        if len(entry.get("reason", "")) < 10:
            errors.append(f"scan_baseline {path}: needs a reason")
    actual = baseline_counts(unmarked)
    for path in sorted(set(allowed) | set(actual)):
        for pattern in sorted(set(allowed.get(path, {})) | set(actual.get(path, {}))):
            a, b = actual.get(path, {}).get(pattern, 0), allowed.get(path, {}).get(pattern, 0)
            if a > b:
                new = [h for h in unmarked if h.path == path and h.pattern == pattern]
                sites = "; ".join(f"{h.line}: {h.text[:90]}" for h in new)
                errors.append(f"{path}: {a} unmarked {pattern} hit(s) ({PATTERNS[pattern]}), baseline allows {b}. "
                              f"Register the criterion with a D-ID signed by the PI (D-035 (5)) and mark it, or mark "
                              f"it 'bmd-criterion: none - <reason>'. Sites: {sites}")
            elif a < b:
                errors.append(f"{path}: baseline allows {b} unmarked {pattern} hit(s) but {a} remain; lower the "
                              f"baseline (it only shrinks)")
    return errors


def report() -> str:
    register = load_register()
    result = scan()
    errors = consistency_errors(register, result.markers) + constant_errors(register) + baseline_errors(
        register, result.unmarked)
    exemptions = [m for m in result.markers if m.ident == "none"]
    pending = [c for c in register["criteria"] if c["status"] == "pending"]
    lines = [
        "### Result criteria (BMD Lab policy D-035 (6))",
        "",
        f"- Register: {len(register['criteria'])} criteria ({len(pending)} pending), "
        f"{len(register.get('retired', []))} retired; policy {register['policy']['version']}",
        f"- Scan: {len(result.hits)} hits, {len(result.hits) - len(result.unmarked)} marked, "
        f"{len(result.unmarked)} unmarked in the baseline ({len(register.get('scan_baseline', {}))} files)",
        f"- `bmd-criterion: none` exemptions: {len(exemptions)}",
        f"- Errors: {len(errors)}",
    ]
    lines += [f"  - {e}" for e in errors]
    if exemptions:
        lines += ["", "Exemptions:"] + [f"- `{m.path}:{m.line}` {m.reason}" for m in exemptions]
    return "\n".join(lines)


RULED_FIELDS = ("decision", "items", "allowed_under", "effect", "applies_to", "constants", "status")


def pr_check(base: dict | None, head: dict, body: str, added_lines: list[str]) -> tuple[bool, list[str]]:
    """D-035 (5) at PR time: may this PR be listed for merge?

    ``base`` is the register on the base branch (None if it has none yet), ``head`` the PR's, ``body`` the PR
    description and ``added_lines`` the lines the PR adds. A criterion that is new, or whose ruled fields
    changed, needs its decision ID in the PR description. Removing a criterion needs no decision (D-035 (5)).
    A baseline count that grows is never listable: it would hide a new unmarked criterion from the test.
    """
    listable, notes = True, []
    base_criteria = {c["id"]: c for c in (base or {}).get("criteria", [])}
    for c in head.get("criteria", []):
        old = base_criteria.get(c["id"])
        changed = [f for f in RULED_FIELDS if old is None or old.get(f) != c.get(f)]
        if not changed:
            continue
        kind = "new" if old is None else "changed (" + ", ".join(changed) + ")"
        cited = re.search(rf"\b{re.escape(c['decision'])}\b", body) is not None
        notes.append(f"{c['id']} {kind}, under {c['decision']} {c['items']}: "
                     + ("decision ID cited in the PR description" if cited else "decision ID NOT in the PR description"))
        if old is not None and old.get("decision") == c.get("decision") and "constants" in changed:
            notes.append(f"{c['id']}: a threshold changed under the same decision {c['decision']}. Check that the PI "
                         f"signed this value; citing the existing decision is not enough by itself.")
        listable &= cited
    for ident in sorted(set(base_criteria) - {c["id"] for c in head.get("criteria", [])}):
        notes.append(f"{ident} removed (no decision needed); it must be listed under 'retired'")
    if base is not None:
        before = {p: e["counts"] for p, e in base.get("scan_baseline", {}).items()}
        for path, entry in head.get("scan_baseline", {}).items():
            for pattern, n in entry["counts"].items():
                if n > before.get(path, {}).get(pattern, 0):
                    listable = False
                    notes.append(f"scan baseline grows: {path} {pattern} {before.get(path, {}).get(pattern, 0)} -> {n}")
    else:
        notes.append("the register is introduced by this PR: its baseline is the initial one")
    exemptions = [line.strip() for line in added_lines if re.search(r"bmd-criterion:\s*none\b", line)]
    notes += [f"new exemption: {line}" for line in exemptions]
    return listable, notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", action="store_true", help="print the unmarked-hit counts per file")
    parser.add_argument("--hits", action="store_true", help="print every unmarked hit")
    parser.add_argument("--pr-check", metavar="BASE_REF", help="D-035 (5) check against the base commit")
    parser.add_argument("--body-file", type=Path, help="the PR description, for --pr-check")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    if args.pr_check:
        import subprocess
        shown = subprocess.run(["git", "show", f"{args.pr_check}:docs/result_criteria.json"], cwd=ROOT,
                               capture_output=True, text=True)
        base = json.loads(shown.stdout) if shown.returncode == 0 else None
        diff = subprocess.run(["git", "diff", "-U0", f"{args.pr_check}...HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout
        scanned = {rel(p) for p in scanned_files()}
        added, current = [], None
        for line in diff.splitlines():
            if line.startswith("+++ "):
                current = line[6:] if line.startswith("+++ b/") else None
            elif line.startswith("+") and current in scanned:
                added.append(f"{current}: {line[1:].strip()}")
        body = args.body_file.read_text(encoding="utf-8") if args.body_file else ""
        listable, notes = pr_check(base, load_register(), body, added)
        print("Result criteria (D-035 (5)): " + ("listable" if listable else "**not listable for merge (D-035 (5))**"))
        for note in notes:
            print(f"- {note}")
        return 0 if listable else 3
    result = scan()
    if args.baseline:
        print(json.dumps(baseline_counts(result.unmarked), indent=2))
        return 0
    if args.hits:
        for h in result.unmarked:
            print(f"{h.path}:{h.line}: {h.pattern}: {h.text[:120]}")
        return 0
    print(report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
