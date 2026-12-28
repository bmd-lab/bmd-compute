"""Custodian's mesh and smearing corrections for one MP24 search step (INCAR policy 6).

Run by the launch bridge as a subprocess, with the search job's own Python
(POWER's pymatgen and Custodian environment), after a candidate's step 3, 4
or 5 has ended::

    python -m backend.structure_search.bridge.custodian_check CALCFOLD LOG STATE_JSON

BMD's ordinary r2SCAN-standard runs go through Custodian with atomate2's
default handlers (``custodian_policy.bmd_custodian_handlers``). A search step
runs VASP directly, so the corrections MP24's gap-dependent mesh relies on
are reproduced here (Q-D2, Q-D4 of INCAR policy 6) with Custodian's own
handler objects, taken from that same list and filtered, never retyped:

* ``VaspErrorHandler`` limited to the ``tet`` and ``dentet`` errors, reading
  the step's own output log (``LOG``, the launcher's per-run VASP stdout)
* ``KspacingMetalHandler`` (a metal run on a semiconductor's KSPACING is
  rerun at 0.22)

Every firing handler is checked and corrected in one pass, in the list's
order, as ``Custodian._do_check`` does. ``correct()`` backs the run up to
``error.N.tar.gz`` in the CalcFold and rewrites the INCAR through
Custodian's ``VaspModder``. ``STATE_JSON`` carries what Custodian keeps in
memory between runs of one job (each handler's ``error_count`` and
``n_applied_corrections``); the new state is printed back, so the
``dentet`` sequence (denser mesh at most twice, then Gaussian smearing)
continues across the launcher's reruns as it does inside one Custodian.

It prints one JSON object. Exit status 0 with ``"status": "checked"`` or
``"status": "handler_failed"``; any other exit status means the check itself
could not run.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any


def _qualified(handler) -> str:
    return f"{type(handler).__module__}.{type(handler).__qualname__}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def search_handlers(output_log: str) -> list:
    """The search's handlers: BMD's Custodian list (policy 2), filtered to INCAR policy 6's corrections.

    The ``VaspErrorHandler`` keeps its class and options from that list and
    reads ``output_log`` for the ``tet`` and ``dentet`` errors only.
    """

    from custodian.vasp.handlers import VaspErrorHandler

    from backend.calculations.custodian_policy import bmd_custodian_handlers
    from backend.structure_search import incar_policy

    handlers = []
    for handler in bmd_custodian_handlers():
        name = _qualified(handler)
        if name not in incar_policy.CORRECTION_HANDLERS:
            continue
        if isinstance(handler, VaspErrorHandler):
            handler = type(handler)(
                output_filename=output_log,
                errors_subset_to_catch=list(incar_policy.CORRECTED_VASP_ERRORS),
                vtst_fixes=handler.vtst_fixes,
            )
        handlers.append(handler)
    found = sorted(_qualified(handler) for handler in handlers)
    if found != sorted(incar_policy.CORRECTION_HANDLERS):
        raise RuntimeError(f"BMD's Custodian handler list gives {found}, not INCAR policy 6's "
                           f"{sorted(incar_policy.CORRECTION_HANDLERS)}")
    return handlers


def _restore(handler, state: dict[str, Any]) -> None:
    saved = state.get(_qualified(handler)) or {}
    if hasattr(handler, "error_count"):
        handler.error_count.update({str(k): int(v) for k, v in dict(saved.get("error_count") or {}).items()})
    handler.n_applied_corrections = int(saved.get("n_applied_corrections", 0))


def _saved(handler) -> dict[str, Any]:
    return {
        **({"error_count": dict(handler.error_count)} if hasattr(handler, "error_count") else {}),
        "n_applied_corrections": int(handler.n_applied_corrections),
    }


def check_and_correct(calcfold: Path, output_log: str, state: dict[str, Any]) -> dict[str, Any]:
    """One ``Custodian._do_check`` pass over the search's handlers in ``calcfold``."""

    import custodian

    calcfold = Path(calcfold)
    handlers = search_handlers(output_log)
    for handler in handlers:
        _restore(handler, state)
    before = set(glob.glob(str(calcfold / "error.*.tar*")))
    corrections = []
    try:
        for handler in handlers:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if not handler.check(directory=str(calcfold)):
                    continue
                if (handler.max_num_corrections is not None
                        and handler.n_applied_corrections >= handler.max_num_corrections):
                    if handler.raise_on_max:  # as Custodian: MaxCorrectionsPerHandlerError ends the job
                        raise RuntimeError(f"{_qualified(handler)} reached its maximum of "
                                           f"{handler.max_num_corrections} corrections")
                    continue  # as Custodian: the correction is not applied
                result = handler.correct(directory=str(calcfold))
            handler.n_applied_corrections += 1
            corrections.append({"handler": _qualified(handler), "errors": list(result.get("errors") or []),
                                "actions": json.loads(json.dumps(result.get("actions") or [], default=str))})
    except Exception as exc:  # noqa: BLE001 - Custodian (skip_over_errors=False) stops the job here
        return {"status": "handler_failed", "error": f"{type(exc).__name__}: {exc}",
                "corrections": corrections, "state": {_qualified(h): _saved(h) for h in handlers}}
    backups = []
    for name in sorted(set(glob.glob(str(calcfold / "error.*.tar*"))) - before):
        path = Path(name)
        backups.append({"file": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)})
    return {
        "status": "checked",
        "corrections": corrections,
        "backups": backups,
        "state": {_qualified(handler): _saved(handler) for handler in handlers},
        "custodian_version": getattr(custodian, "__version__", None),
    }


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3:
        print("usage: python -m backend.structure_search.bridge.custodian_check CALCFOLD LOG STATE_JSON",
              file=sys.stderr)
        return 2
    calcfold, output_log, state_text = args
    state = json.loads(state_text)
    if not isinstance(state, dict) or not os.path.isabs(output_log):
        print("STATE_JSON must be an object and LOG an absolute path", file=sys.stderr)
        return 2
    print(json.dumps(check_and_correct(Path(calcfold), output_log, state), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
