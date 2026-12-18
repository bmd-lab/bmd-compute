# Phase diagram (analysis only)

The front page's **Phase diagram** choice (`GET/POST /phase-diagram`) builds the
0 K convex hull of a chemical system (1-4 elements, e.g. `Li-Fe-O` or a formula
such as `LiFeO2`) from calculations BMD has already finished. It never prepares,
submits or changes anything. It is not a Desired Output: Desired Outputs are
workflows for a single structure that end in a submission.

Code: `phase_diagram/`.

## Where the energies come from

There is no results database (see `architecture.md`). The page reads POWER over
one SSH connection with two bounded, read-only remote Python calls
(`remote_scan.py`):

1. the BMD job records (`<logs>/job_<ID>.json`, newest first, at most 3000),
   keeping runs whose submitted structure lies inside the chemical system;
2. for the Relaxed Energy runs among them (at most 200), the final static's
   `vasprun.xml` and `KPOINTS`.

The recipe and the final result directory of each run are decided locally with
BMD Compute's own code (`backend.results.results_location_from_submission_spec`,
`desired_output_from_workflow_spec`). Results are cached in process for 10
minutes per chemical system; the form can force a re-read.

The scan covers every run in the shared guest workspace, consistent with the
shared-service model in which Resume by job ID is already open to all users.

## Which runs share the BMD hull (`compatibility.py`)

Raw BMD-standard energies, with no correction scheme. A run is used only if:

- it is a **Relaxed Energy** calculation (the final PBE Static Energy's energy is used);
- the final static finished (complete `vasprun.xml`) and is electronically converged;
- the functional is plain PBE (no meta-GGA, no hybrid);
- the POTCAR set is **PBE_64**;
- the final static followed a static k-point rule in
  `HULL_REQUIRED_STATIC_KPOINT_RULES` (now only `bmd_compute.static_kpoints/1`:
  a Gamma-centred mesh with N_i = ceil(|b_i| / 0.020 1/A); Lee Burton,
  17 Dec 2026). The evidence is the static's own KPOINTS: the rule named in its
  comment line, Gamma-centred, with the mesh the rule gives for the structure
  the static ran on. Runs made before the rule ("static k-mesh predates the
  0.020 Å⁻¹ standard") and runs where an explicit k-point setting or the
  Gamma-only modifier overrode it are excluded.

Then, for each element, all runs containing it must use the same POTCAR and the
same +U (no +U counts as 0): GGA and GGA+U energies are not mixed. Where runs
disagree, the treatment used by most runs is kept and the rest are excluded.
Every excluded run is listed on the page with its reason(s).

The k-point rule arrives with the static k-point standard (PR #97). Until runs
are made with it, no run is eligible and the BMD hull stays empty.

## What is shown

- the hull plot (pymatgen `PDPlotter`, Plotly backend; 2-4 elements);
- per entry: formula, job ID, atoms, energy per atom, formation energy per atom,
  energy above hull (meV/atom), stable or not, and decomposition products;
- the stable phases;
- the excluded runs and why;
- if a pure element has no eligible run, the missing endpoints instead of a hull.

## Materials Project comparison (optional)

A separate hull of Materials Project's own GGA/GGA+U entries (MP2020 corrections
applied by Materials Project), never combined with BMD entries: BMD and Materials
Project energies use different inputs. Available only when the deployment has
`mp-api` installed and `MP_API_KEY` set; otherwise the page says so.

## Limitations

- The hull is only as complete as the calculations that exist. A competing phase
  that was never calculated to the same standard is missing, which can make
  other phases look stable.
- No corrections: formation energies of oxides, fluorides and other anion
  compounds carry the uncorrected PBE errors (e.g. the O2 reference).
  Comparisons between eligible runs are what the page is for.
- 0 K only: no temperature, pressure or open-element (chemical potential) diagrams.
- The scan is bounded (3000 job records, 200 results); the page says when it
  was truncated. A durable energy index would remove the bound.

## Where it runs

`phase_diagram/` is a web-service package outside `backend/` (like
`publication_methods/`), so it is not part of the runtime package staged to
POWER: the runtime manifest and every prepared attempt are unchanged. Its
`remote_scan.py` is sent as source to the remote Python for each scan, the same
way `backend/remote_result_parser.py` is for Load Results.
