"""v1.3.1 search plans pinned: requests without the optional random seed and node exclusion.

The values were computed with the released v1.3.1 code (commit 91cc857), the repository's ENMAX metadata and the
default configuration, with the placeholder bridge path below and no generator provenance. A request that does not
use ``random_seed`` or ``excluded_nodes`` must keep exactly these plan digests, resource acknowledgements and
``INPUT.txt`` files.

Search-defaults policy v2 (8 Dec 2026: numGenerations default 50 -> 100, USPEX's documented default) changed every
plan digest, because each plan records the defaults policy. The resource acknowledgements are unchanged, and so are
the ``INPUT.txt`` files of requests that set their generations (SiO2, shared Si8, the explicit Si8 spec); only the
two requests that take the default generations (Si, Mg2SiO4) now write ``100 : numGenerations``. (The two execution-acceptance digests are also pinned in tests/test_uspex_execution_kit.py.)

Structure-search admission v4 and INCAR policy v3 (compositions are searched with BMD's automatic treatments:
spin polarisation, DFT+U, SOC) and the finalist record (ordinary Relaxed Energy calculations) changed every plan
digest again, because each plan records them. These requests contain no
SOC element: their resource acknowledgements, ``INPUT.txt`` files and INCARs are unchanged.

INCAR policy v4 and search-defaults policy v3 (16 Dec 2026: step 5 is the BMD Static standard, tetrahedron
smearing and KresolStart 0.020, without SOC) changed every plan digest, every ``INPUT.txt`` (step 5's KresolStart)
and the Si ladder's ``INCAR_5`` (``ISMEAR = -5`` instead of 0). Steps 1-4 and the resource acknowledgements are
unchanged.
"""

from __future__ import annotations


BRIDGE = "/bmd/placeholder/bmd_bridge.sh"
SHARED = {"STRUCTURE_SEARCH_PARALLEL_RELAXATIONS": 3, "STRUCTURE_SEARCH_RANKS_PER_RELAXATION": 16,
          "STRUCTURE_SEARCH_EXCLUSIVE_NODE": False, "STRUCTURE_SEARCH_JOB_MEMORY": "32G",
          "STRUCTURE_SEARCH_LAUNCH_MODE": "srun_steps"}
SI8_SPEC = dict(elements=["Si"], counts=[8], min_atoms=8, max_atoms=8, num_generations=20, stop_criterion=8,
                kresol_start=[0.1, 0.08, 0.06, 0.04, 0.020], walltime="48:00:00", population_size=12,
                initial_population_size=24)
# The frozen five-step ladder for Si (Diagnostic A, Experiment E and the Si8 benchmark design).
SI_LADDER_SHA256 = {
    "INCAR_1": "6e4749b2427f50073aab33a5d1e5b19e4cd2222a182b2ddd258ba13ffdab50d5",
    "INCAR_2": "3fdfff7bde3712b3185ae2a21c10b36c5eddfce284e0662eaafc101150238b09",
    "INCAR_3": "48fe4194602f06dc5813d67efb60611315a541d56e532bf9336495648283c166",
    "INCAR_4": "e0c6e6f3fa870ed266dae9f31b813a3734f4a3376f1ceb0ab86b03cef3f2fe38",
    "INCAR_5": "487867f76466eeb55fd5b36d8dc63a5c0de6c4c81fabcd3f2d536ddeea4d7ddd",  # INCAR policy v4: ISMEAR -5
}

PINS = [
    ("exclusive", "Si", {},
     "sha256:6680981669623cd7c3a89322959590d4ae1a86e4440c9f5bf1f331f9e819dfa9",
     "sha256:3a4d25afc55bc485543b3561567795e13add6a5e81f9319ff08d239a28b6ecaf",
     "ff5bdcce2993fcdd3e8dc5b0fff9d86b2499be1dd7a842b1c65fa4138d8e3c8d"),
    ("exclusive", "SiO2", {"max_atoms": 12, "num_generations": 30},
     "sha256:2c4608ceeed0fe3575fdc175955f7408e8d8867251abeeef0488ed9969bf4086",
     "sha256:3a4d25afc55bc485543b3561567795e13add6a5e81f9319ff08d239a28b6ecaf",
     "b03e356affc3d2fa76be9449684daa95684af4f00dcc9c7174863caec9839587"),
    ("shared", "Si", {"min_atoms": 8, "max_atoms": 8, "num_generations": 30, "walltime": "168:00:00"},
     "sha256:f6af5161e3df96059f415b04701e8540d581a3ceea2d1ad8133a8477965f83f5",
     "sha256:b2f9585aab7a4588b207f4c0c92e310dea890c55f2c9b993375b09cdc0cf2f28",
     "a763d28ca1da1c0ce47bd00c4070acc5f4367b4d006c7881c9af4ea2e3576b7c"),
    ("shared", "Mg2SiO4", {},
     "sha256:157211282f8700c3a0da6a4c756ef7d7a162f8a88ca636ca822cebc32da86510",
     "sha256:b2f9585aab7a4588b207f4c0c92e310dea890c55f2c9b993375b09cdc0cf2f28",
     "c94bcdfc8aecf4fb25a38540f63a8d1cb5dc07cc47f5f00f56db6cc8579ec5d1"),
]


_PROBE = r"""
import hashlib, json, sys, warnings
warnings.simplefilter("ignore")
from backend import config
from backend.structure_search import job
from backend.structure_search.prediction_plan import AdvancedSettings
from backend.structure_search.search_plan import build_search_plan, build_search_plan_from_formula, render_prepared_files
from backend.structure_search.spec import StructureSearchSpec
cases = json.loads(sys.argv[1])
defaults = {name: getattr(config, name) for name in cases["shared"]}
out = []
for case in cases["plans"]:
    for name, value in (cases["shared"] if case["profile"] == "shared" else defaults).items():
        setattr(config, name, value)
    if case["kind"] == "spec":
        spec = StructureSearchSpec(**{k: tuple(v) if isinstance(v, list) else v for k, v in case["spec"].items()})
        plan = build_search_plan(spec, generator={}, **case["extra"])
    else:
        plan = build_search_plan_from_formula(case["formula"], AdvancedSettings(**case["advanced"], **case["extra"]),
                                              generator={})
    files = render_prepared_files(plan, bridge_path=cases["bridge"], generator={})
    out.append([plan.digest, job.resource_request_sha256(plan), hashlib.sha256(files["INPUT.txt"]).hexdigest(),
                {name: entry["sha256"] for name, entry in plan.record["incar_files"].items()}])
print(json.dumps(out))
"""


def _clean_process(plans):
    """Plan in a clean process (no test configuration, no BMD_ environment), as the execution-kit pins do."""

    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    environment = {key: value for key, value in os.environ.items() if not key.startswith("BMD_")}
    cases = json.dumps({"plans": plans, "shared": SHARED, "bridge": BRIDGE})
    result = subprocess.run([sys.executable, "-W", "ignore", "-c", _PROBE, cases], capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parents[1], env=environment, check=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


BLANKS = ({}, {"random_seed": None, "excluded_nodes": None}, {"random_seed": "", "excluded_nodes": ""})


def test_v131_plans_are_unchanged_when_the_new_fields_are_omitted_or_blank():
    plans, expected = [], []
    for profile, formula, advanced, digest, acknowledgement, input_sha256 in PINS:
        for extra in BLANKS:
            plans.append({"kind": "formula", "profile": profile, "formula": formula, "advanced": advanced,
                          "extra": extra})
            expected.append([digest, acknowledgement, input_sha256])
    for extra in ({}, {"excluded_nodes": None}, {"excluded_nodes": ""}):
        plans.append({"kind": "spec", "profile": "exclusive", "spec": SI8_SPEC, "extra": extra})
        expected.append(["sha256:462a44c8d1390b2aa1ba68684d08df88b7a99f3c572042a6d71f91f07242a605",
                         "sha256:c40c7fc1c020845b26997a7a85a2a5fa1d012e48b0ca394ea2d47ef34cc63086",
                         "7282f24b597f69af2df2525c9e8e85f00a8237cbec222f4bd6c780d3c9cc264a"])
    found = _clean_process(plans)
    assert [row[:3] for row in found] == expected


def test_the_benchmark_request_keeps_the_frozen_si_ladder():
    advanced = {"min_atoms": 8, "max_atoms": 8, "num_generations": 30, "walltime": "168:00:00"}
    plans = [{"kind": "formula", "profile": "shared", "formula": "Si", "advanced": advanced, "extra": extra}
             for extra in ({}, {"random_seed": 20261126, "excluded_nodes": "compute-0-270"})]
    for row in _clean_process(plans):
        assert row[3] == SI_LADDER_SHA256
