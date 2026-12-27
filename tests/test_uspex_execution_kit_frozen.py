"""The USPEX acceptance kit is frozen to v1.11.0 (decision D2, r2SCAN spec section 11).

From v2.0.0 every subcommand refuses before it reads a ROOT, plans, stages or submits, and names the v1.11.0 tag
to run it from. The approved plan digests stay as history constants: v1.11.0 (feb3628) reproduces them, and they
are not re-pointed. (v1.11.0: the kit ran; its 57 driver and evidence-script tests are reproduced there.)
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "reference" / "uspex_pilot" / "staging_validation" / "run_staging_validation.py"


def load_kit():
    spec = importlib.util.spec_from_file_location("frozen_uspex_kit", KIT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ARGUMENTS = {
    "setup": ["--execution"],
    "submit": ["--confirm-attempt", "00000000", "--confirm-walltime", "04:00:00"],
    "cancel": ["--confirm-attempt", "00000000", "--confirm-job", "9001"],
}


@pytest.mark.parametrize("command", load_kit().SUBCOMMANDS)
def test_every_subcommand_refuses_and_names_v1_11_0(command, tmp_path):
    root = tmp_path / "root"
    probe = (
        "import runpy, sys; sys.argv = sys.argv[1:]\n"
        "try:\n    runpy.run_path(sys.argv[0], run_name='__main__')\n"
        "except SystemExit as exit:\n"
        "    loaded = sorted(m for m in sys.modules if m.split('.')[0] in ('backend', 'compute_api', 'main'))\n"
        "    print(repr(loaded)); raise\n"
    )
    result = subprocess.run([sys.executable, "-c", probe, str(KIT), command, str(root), *ARGUMENTS.get(command, [])],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 2
    assert "frozen (decision D2)" in result.stderr
    assert "run it from the v1.11.0 tag (feb3628)" in result.stderr
    assert "Nothing was read, planned, staged or submitted." in result.stderr
    assert result.stdout.strip() == "[]"  # neither the backend nor the machine API was imported
    assert not root.exists()


def test_the_subcommands_are_the_v1_11_0_kits():
    assert load_kit().SUBCOMMANDS == (
        "setup", "preflight", "run", "promote", "evidence", "submit", "observe", "cancel",
        "acceptance-evidence", "execution-evidence", "archive",
    )


def test_the_approved_plans_are_the_v1_11_0_history_constants():
    kit = load_kit()
    # Lee approved the kit runs as these plan records; v1.11.0 (feb3628) reproduces them. v2.0.0's planner gives
    # other digests for the same requests (only the recorded method considerations policy version differs).
    assert kit.APPROVED_PLAN_DIGESTS == {
        "execution": "sha256:063369d17f120a00fffcad60a554d6487f5435a8e156cc991b72efd9b790f3b0",
        "execution_shared": "sha256:98ac87d6ed469062ecea0bc68c8eba9aeccbf9332c626599c8f0cc89d7e6294a",
        "execution_au_shared": "sha256:1907c09f0f67930e3c8a6521b0001d946b64ac67aece308432a844c129f03a86",
    }
    assert kit.EXECUTION_PLAN_DIGEST == kit.APPROVED_PLAN_DIGESTS["execution"]
    assert (kit.FROZEN_AT_VERSION, kit.FROZEN_AT_COMMIT) == ("v1.11.0", "feb3628")


def test_the_kit_keeps_no_driver_code():
    source = KIT.read_text(encoding="utf-8")
    for absent in ("import backend", "from backend", "import compute_api", "from compute_api", "import subprocess",
                   "sbatch", "scancel", "ssh "):
        assert absent not in source, absent
