"""v1.3.1 search plans pinned: requests without the optional random seed and node exclusion.

The values were computed with the released v1.3.1 code (commit 91cc857), the repository's ENMAX metadata and the
default configuration, with the placeholder bridge path below and no generator provenance. A request that does not
use ``random_seed`` or ``excluded_nodes`` must keep exactly these plan digests, resource acknowledgements and
``INPUT.txt`` files.

Search-defaults policy v2 (8 Dec 2026: numGenerations default 50 -> 100, USPEX's documented default) changed every
plan digest, because each plan records the defaults policy. The resource acknowledgements are unchanged, and so are
the ``INPUT.txt`` files of requests that set their generations (SiO2, shared Si8, the explicit Si8 spec); only the
two requests that take the default generations (Si, Mg2SiO4) now write ``100 : numGenerations``. (The execution-acceptance digests are the frozen kit's v1.11.0 history constants, in
reference/uspex_pilot/staging_validation/run_staging_validation.py and tests/test_uspex_execution_kit_frozen.py.)

Structure-search admission v4 and INCAR policy v3 (compositions are searched with BMD's automatic treatments:
spin polarisation, DFT+U, SOC) and the finalist record (ordinary Relaxed Energy calculations) changed every plan
digest again, because each plan records them. These requests contain no
SOC element: their resource acknowledgements, ``INPUT.txt`` files and INCARs are unchanged.

INCAR policy v4 and search-defaults policy v3 (16 Dec 2026: step 5 is the BMD Static standard, tetrahedron
smearing and KresolStart 0.020, without SOC) changed every plan digest, every ``INPUT.txt`` (step 5's KresolStart)
and the Si ladder's ``INCAR_5`` (``ISMEAR = -5`` instead of 0). Steps 1-4 and the resource acknowledgements are
unchanged. (The new digests and INPUT.txt hashes were computed on Windows with the runtime settings' paths forced to
POSIX, a method that reproduces every earlier pin exactly; CI on Linux confirms them.)

Finalist selection v1 and search-defaults policy v4 (16 Dec 2026: every distinct structure within 5 meV/atom of the
lowest is a finalist, each given the ordinary Static Energy) changed every plan digest; ``INPUT.txt``, the INCARs and
the resource acknowledgements are unchanged.

Rebased onto main (#101, #102; 23 Dec 2026): the search's treatments are recorded as coming from the
composition-only resolver, which changed every plan digest only. INCAR policy v5 (19 Dec 2026 decision: DFT-D3(BJ)
on step 4 for each 0D/2D candidate, decided by the launch bridge; ``per_candidate_dispersion``) changed every plan
digest again; ``INPUT.txt``, the INCARs (which never carry ``IVDW``) and the resource acknowledgements are
unchanged.

Method considerations policy 9 (BMD standard 3, the r2SCAN switch, 27 Dec 2026: DFT+U raised only on plans with a
PBE Relax/Static stage) changed every plan digest only, because ``per_candidate_dispersion`` records the policy
version (8 -> 9); every other field of the plan record, ``INPUT.txt``, the INCARs and the resource acknowledgements
are unchanged. The old digests are reproduced by v1.11.0 (feb3628), whose runtime package is ``594603c9…``; the new
digests are v2.0.0's, computed on Linux (WSL, the local gate's runtime).

The phase diagram on the r2SCAN standard (r2SCAN spec PR 5, 28 Dec 2026: finalists get ``phase_diagram_static``
policy 2, the r2SCAN static, recorded in the plan's refinement record with its rule text and the protocols
``r2scan_standard/1`` and ``phase_diagram_static/2`` instead of ``static_kpoints/1``) changed every plan digest only;
``INPUT.txt``, the INCARs (the search ladder stays PBE until spec PR 6) and the resource acknowledgements are
unchanged. The digests before it are PR 4's (above); v1.11.0 (feb3628) reproduces the v1.11.0 values; computed on
Linux (WSL, the local gate's runtime).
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
     "sha256:e8a620a37b15ea74495078e6ec94fb49416b29193c4df57766f565962cd06b81",
     "sha256:3a4d25afc55bc485543b3561567795e13add6a5e81f9319ff08d239a28b6ecaf",
     "59c8bb094c98879d0042a96d03c4839b05f61935be6997d0ad5038f825ca2d5a"),
    ("exclusive", "SiO2", {"max_atoms": 12, "num_generations": 30},
     "sha256:1505dd91ed44e5c3d4de344ab569b75d02ec21e81cc0f2ae5e15a2fa61d4459c",
     "sha256:3a4d25afc55bc485543b3561567795e13add6a5e81f9319ff08d239a28b6ecaf",
     "745a0cba699f169f7e71b020bca5a4071afb3b7e9c6ed1ecf8e77c5b97ae9ceb"),
    ("shared", "Si", {"min_atoms": 8, "max_atoms": 8, "num_generations": 30, "walltime": "168:00:00"},
     "sha256:1e2eeacefb05e94635562f9795a3b12c6d6eaff42cd9bec522a23ee04da6425e",
     "sha256:b2f9585aab7a4588b207f4c0c92e310dea890c55f2c9b993375b09cdc0cf2f28",
     "b86f66e4c430d43e1f4b594ef21f9f60a630935b8afcb6f0883e6a488d6ccac1"),
    ("shared", "Mg2SiO4", {},
     "sha256:02fee52e08279edbc9a1097e2457ef1ba5794f003d6ef6feb41f2b19646b8b90",
     "sha256:b2f9585aab7a4588b207f4c0c92e310dea890c55f2c9b993375b09cdc0cf2f28",
     "9ba7de89c3f6cf7dd0e6531ec54b10d90e480e645d2a49b030f06e4bbde47950"),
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
        expected.append(["sha256:2382cee45f9a41aa2a9e119a8baa7ae04a64aebd2ea453a920c9e2583f08ed64",
                         "sha256:c40c7fc1c020845b26997a7a85a2a5fa1d012e48b0ca394ea2d47ef34cc63086",
                         "5c0debcaf188ae2a2d6fe4692c20c1e652188015448dfc20dccb77bcb3af21bb"])
    found = _clean_process(plans)
    assert [row[:3] for row in found] == expected


def test_the_benchmark_request_keeps_the_frozen_si_ladder():
    advanced = {"min_atoms": 8, "max_atoms": 8, "num_generations": 30, "walltime": "168:00:00"}
    plans = [{"kind": "formula", "profile": "shared", "formula": "Si", "advanced": advanced, "extra": extra}
             for extra in ({}, {"random_seed": 20261126, "excluded_nodes": "compute-0-270"})]
    for row in _clean_process(plans):
        assert row[3] == SI_LADDER_SHA256
