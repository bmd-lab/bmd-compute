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

INCAR policy 6 and structure-search admission v5 (USPEX PR D, 28 Dec 2026: the MP24 ladder, PBEsol steps 1-2 and
MP24's pre-relaxation, r2SCAN relaxation and static on steps 3-5, MP24 POTCARs, per-candidate KSPACING and
Custodian's tet/dentet/KspacingMetal corrections, no DFT+U, DFT-D3 or SOC) changed every plan digest and every
INCAR (the frozen Si ladder below included). ``INPUT.txt`` and the resource acknowledgements are unchanged. The
digests and INCAR hashes before it are r2SCAN spec PR 5's (in git history); v1.11.0 (feb3628) reproduces its own
values. Computed on Linux (WSL, the local gate's runtime). In PR D's review the finalists' record text, part of
every plan, stopped naming the removed ``step4_dispersion`` origin; that moved the four formula digests and the
Si8 spec digest again (before: 0c93a078…, 6f4ce75f…, 3e27f47c…, 800f4bc8…, 7d634088…; v1.11.0 (feb3628)
reproduces its own values). The geometry-convergence removal and the common VASP settings (v2.0.0, 28 Dec
2026) replaced the search's plane-wave cutoff record with the POTCAR identity record (``incar_policy_record``
key ``potcar_record``), which moved the four formula digests and the Si8 spec digest only (before: ea53e860…,
d8f88be8…, 2326a5f9…, 9297597a…, 5449ec01…). ``INPUT.txt``, every INCAR and the resource acknowledgements
are unchanged. Computed on Linux. "BMD returns results; only VASP decides" (28 Dec 2026: step validity policy
2 in the plan's step-validity record and a new lab-decision row, the plan's KSPACING record stating the 0.22
fallback when a gap check does not complete) moved
the four formula digests and the Si8 spec digest only (before: 1ce5126d…, cf7de9b3…, 2ef52fa7…, dcef2084…,
2cf97f1c…). ``INPUT.txt``, every INCAR and the resource acknowledgements are unchanged. Computed on Linux.
Finalist selection policy 2 (28 Dec 2026, Lee Burton: BMD groups no finalists; the plan's selection record
states no BMD deduplication and the grouping decision) moved the same five digests only (before: 18cc623d…,
fc48b6fa…, dc03b327…, e0fb0275…, ed0f3e62…). Computed on Linux.
The D-035 result-criteria markers (bmd-compute #129, 30 Dec 2026; Lee Burton: "ok go with option 1, re-pin") are
comment lines only, but six of them are in ``bmd_bridge.sh``, whose SHA-256 every plan records
(``execution.bridge.sha256``). That moved the same five digests only (before: 0e91b6be…, b750856c…, 7c201075…,
1175123d…, 25ace6bc…). ``INPUT.txt``, every INCAR and the resource acknowledgements are unchanged. Attempts on the
live service that are not yet submitted when this deploys must be prepared again (``plan_changed``). Computed on
Linux.
The PBEsol base (r2SCAN spec section 13, signed 1 Jan 2027; v3.0.0: search admission policy 6 and the r2SCAN
standard's recorded changes) moved the same five digests only (before: 4b4b7e9e…, e0a6e670…, fe83113a…, c4b7ced5…,
aa9cdd63…). ``INPUT.txt``, every INCAR and the resource acknowledgements are unchanged. Attempts not yet submitted
when this deploys must be prepared again (``plan_changed``). Computed on Linux.
"""

from __future__ import annotations


BRIDGE = "/bmd/placeholder/bmd_bridge.sh"
SHARED = {"STRUCTURE_SEARCH_PARALLEL_RELAXATIONS": 3, "STRUCTURE_SEARCH_RANKS_PER_RELAXATION": 16,
          "STRUCTURE_SEARCH_EXCLUSIVE_NODE": False, "STRUCTURE_SEARCH_JOB_MEMORY": "32G",
          "STRUCTURE_SEARCH_LAUNCH_MODE": "srun_steps"}
SI8_SPEC = dict(elements=["Si"], counts=[8], min_atoms=8, max_atoms=8, num_generations=20, stop_criterion=8,
                kresol_start=[0.1, 0.08, 0.06, 0.04, 0.020], walltime="48:00:00", population_size=12,
                initial_population_size=24)
# The five-step ladder for Si (Diagnostic A, Experiment E and the Si8 benchmark design ran the PBE ladder of
# INCAR policy 4-5: INCAR_1-5 6e4749b2…, 3fdfff7b…, 48fe4194…, e0c6e6f3…, 487867f7…, v1.11.0 feb3628).
# INCAR policy 6 (USPEX PR D): the MP24 ladder.
SI_LADDER_SHA256 = {
    "INCAR_1": "f94724490b79ee48b3344baa4c3b776784412d067a5fe6623120b28d52352d3c",
    "INCAR_2": "e8eb48768d054cb4ff07f9ecbdcb3d35cbf68839c0bcd85aca386e5b13e5209a",
    "INCAR_3": "de79bf748fff6821a5d17a7136fda1034dbc42bc5e9905b87af8bfceeaa69dca",
    "INCAR_4": "5283e6fe3a4128ae0ba18f53a71b87c0ba80716e6dcf20e7bb59c08984e152c7",
    "INCAR_5": "19b99401f95154a932cf492c894097315350a7716385f2eaee9352051e860fc5",
}

PINS = [
    ("exclusive", "Si", {},
     "sha256:5a0520ce1bc9f0cbc095e9b6ceae4d57893544582a578ab9fbfca6c622c30587",
     "sha256:3a4d25afc55bc485543b3561567795e13add6a5e81f9319ff08d239a28b6ecaf",
     "59c8bb094c98879d0042a96d03c4839b05f61935be6997d0ad5038f825ca2d5a"),
    ("exclusive", "SiO2", {"max_atoms": 12, "num_generations": 30},
     "sha256:3261403fe9fc94aa6cde29565b88cd0f1abf36bbfd5bee79c8ce475b0f15e103",
     "sha256:3a4d25afc55bc485543b3561567795e13add6a5e81f9319ff08d239a28b6ecaf",
     "745a0cba699f169f7e71b020bca5a4071afb3b7e9c6ed1ecf8e77c5b97ae9ceb"),
    ("shared", "Si", {"min_atoms": 8, "max_atoms": 8, "num_generations": 30, "walltime": "168:00:00"},
     "sha256:9630b20493d24621b1607ef23fc9c1b7beeab7ad40d9ce8e2baf265a9bef5658",
     "sha256:b2f9585aab7a4588b207f4c0c92e310dea890c55f2c9b993375b09cdc0cf2f28",
     "b86f66e4c430d43e1f4b594ef21f9f60a630935b8afcb6f0883e6a488d6ccac1"),
    ("shared", "Mg2SiO4", {},
     "sha256:1904aebd1679a00da1dcd91c8e3f14594921a64f6772776445c7b24544e750ec",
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
        expected.append(["sha256:0d004ec9c7c0a57c410a88c89ed9e9a6fcc977708a71b8a579dd4870c5beda66",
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
