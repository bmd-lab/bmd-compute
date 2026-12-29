# Phase diagram

Places a BMD-relaxed compound on the 0 K convex hull of its chemical system.
Design approved by Lee Burton, 18 Dec 2026 ("lets do it my way as simply as
possible as a first release"); moved onto the r2SCAN standard by r2SCAN spec
PR 5 (`docs/r2scan-standard-spec.md` sections 5 and 10, Q10; recommendations
accepted 26 Dec 2026, MP24 amendment 27 Dec 2026).

## Level of theory

**Spin-polarised r2SCAN single points on BMD r2SCAN-relaxed or MP-relaxed
geometries.**

Rationale (Lee Burton): the structures are experimentally reported and were
relaxed at a comparable level of theory, so relative energy errors should be
small enough not to change the phase diagram. It builds on the earlier
workflows rather than replacing them.

Every hull entry gets one r2SCAN static, the hidden Desired Output
`phase_diagram_static` (policy `bmd_compute.phase_diagram_static/2`,
`backend/calculations/phase_diagram_recipe.py`; `methodology.md` section 1).
Its stage is the BMD standard's r2SCAN static (`r2scan_standard` job
`static`, atomate2's `MP24StaticMaker`), the same calculation as Energy only:

- MP24's settings: ENCUT 680 eV, KSPACING 0.22 1/A with no KPOINTS file
  (no earlier job, so no gap to scale it), ISMEAR -5, MP24's POTCAR choices on
  PBE_64; the SOC rule and admission as for every static;
- **never +U**: r2SCAN standard runs carry no +U, oxides included;
- **always Spin Polarised**, by BMD's always-on spin rule (`spin.always_on`),
  with the pymatgen/Materials Project default starting moments on every
  stage, SOC stages included (`methodology.md` section 6; Lee Burton,
  19 Dec 2026). The recipe checks it and refuses a plan with a stage that is
  not Spin Polarised. A static that also receives SOC runs
  noncollinear (`vasp_ncl`): no `ISPIN` is written and the spin polarisation
  is the non-zero vector starting moments. A molecular oxygen solid starts
  ferromagnetic and may converge to a ferromagnetic rather than the
  antiferromagnetic state;
- **never dispersion-corrected**: BMD gives DFT-D3 to PBE stages only, so the
  r2SCAN stage never receives it; the triggers that fired (the 2D connectivity
  rule, a 0D rule, or a later one) are still recorded as removed, and the plan
  is refused if a dispersion setting is ever present.

No force or stress gating, and no filtering of how the Materials Project
relaxed a structure. Since emmet ranks r2SCAN structures first
(`VASP_STRUCTURE_QUALITY_SCORES`), MP's material structure is already its
r2SCAN one wherever MP has one; BMD records the functional of the task the
structure came from (provenance only).

## Workflow

1. **Unlock.** Phase diagram is locked for a compound until it has an ended
   BMD calculation (any SLURM state) whose final relaxation is the BMD standard
   r2SCAN relaxation, converged by VASP, (`r2scan_standard` job `relax`: Relaxed Energy, Relaxed
   structure, or a Custom PBEsol -> r2SCAN pair). The user starts from that
   job ID (`/phase-diagram`, or the link on the finished relaxation's
   results); the link is shown only on jobs that can unlock it. The CONTCAR of
   that r2SCAN relaxation is used as-is, and the hull marks the state its job
   ended in (Q3, Lee Burton, 28 Dec 2026: a TIMEOUT job's converged r2SCAN
   relaxation is on the hull, marked TIMEOUT; an unconverged one gives "VASP did
   not converge this stage (...); no result is provided"). Up to v1.11.0 only
   a COMPLETED job with exit code 0:0 unlocked. Before spec PR 5 the PBE
   Standard Geometry Relaxation unlocked it (`phase_diagram_static/1`).
2. **Competing phases.** Materials Project `summary.search` over every
   subsystem with `theoretical=False`; MP-relaxed structures as served, as-is.
   - MP's material IDs are used exactly as MP returns them: BMD merges no
     phases and matches no structures (selection policy 2, Lee Burton, 28 Dec
     2026; bmd-policy #18, D-036 (3)(f)).
   - The MP phases that match the BMD compound are those MP's own structure
     search returns: mp-api `MPRester.find_structure(structure,
     allow_multiple_results=True)`. These phases are replaced by the BMD
     structure. Every ID is recorded (`materials_project.target_match`). The
     record also holds the mp-api and emmet-core versions and the tolerances
     mp-api used. An empty list is recorded as "no MP entry matches".
     - find_structure runs pymatgen's `StructureMatcher` on BMD's side,
       configured by mp-api. In mp-api 0.46.5 that is `primitive_cell=True,
       scale=True, attempt_supercell=False, ElementComparator`, with
       emmet-core's tolerances (ltol 0.2, stol 0.3, angle_tol 5° in
       emmet-core 0.87.1).
     - It compares against MP's non-deprecated structures of the same
       reduced formula.
     - MP documents no tolerances on docs.materialsproject.org. They are read
       from mp-api at run time.
   - Up to v1.11.0 (feb3628, selection policy 1) BMD did this differently. It
     merged the phases of one composition with pymatgen's `StructureMatcher`
     (defaults), and replaced the MP phases its own matcher matched to the
     BMD compound.
   - Every element must have an experimental phase, otherwise the diagram
     stops (no substitution).
   - **Limit:** up to 30 phases with the smallest MP `energy_above_hull`
     (ties: fewer atoms per cell, then MP ID); fewer than 30 are all taken.
     If the cut would leave an element with no phase (only possible with more
     than 30 stable phases), that element's lowest phase is added anyway.
3. **Review** (`/phase-diagram/<group-id>`): one row per phase with space
   group, atoms, MP energy above hull, provenance, treatments, "reuse" or
   "will calculate" and the estimated core-hours (the planner's automatic
   walltime estimate x CPUs), the total, the cut-off and the phases left out.
   Nothing is submitted until the user confirms.
4. **Submit:** each new static goes through the machine-API execution path
   (`compute_api.execution.execute_attempt`, principal
   `browser:phase_diagram`) with the plan digest shown at review and a
   deterministic attempt ID (group ID + structure hash), so a retry never
   submits twice. A plan is refused unless it is r2SCAN (METAGGA R2SCAN, no
   LHFCALC) with no +U, uses MP24's KSPACING with no KPOINTS file, is
   spin-polarised, has no dispersion and records the recipe policy.
5. **Track** with the existing attempt lookup ("Refresh status").
6. **Hull** once every member's job has ended: the static of every ended job,
   in any SLURM state, is read on POWER (read-only), one section per static
   with a 300 s silence limit (a static not read in time is read at the next
   refresh), and each row shows the state its job ended in. A static VASP did
   not converge is listed with "VASP did not converge this stage (electronic:
   NELM reached); no result is provided" and no values (28 Dec 2026; up to
   v1.11.0 only SUCCESS jobs were read, within 300 s and 16 MiB in all). The
   statics are checked for compatibility and combined with pymatgen's
   `PhaseDiagram`. Raw energies, no correction scheme. Per run:
   recipe policy 2 (a policy-1 static is excluded as "functional is not r2SCAN
   (earlier BMD standard)"), METAGGA R2SCAN with GGA unset and no LHFCALC, no
   `LDAU` ("r2SCAN standard runs carry no +U"), no `IVDW`, spin-polarised,
   PBE_64 POTCARs, MP24's k-points (KSPACING 0.22 1/A in the INCAR and no
   KPOINTS file), converged, and the BMD standard's POTCAR for each element
   (MP24's table): a run with another POTCAR is excluded and listed as
   "POTCAR X for El, the standard is Y", and the hull is built from the rest
   (item 7 and Q7, Lee Burton, 28 Dec 2026). Every excluded run is listed with
   its reasons; nothing is dropped silently. History: from 26 Dec 2026 to
   v1.11.0 (feb3628) runs that disagreed on an element's POTCAR were not
   compared with the table: **no hull was built** and the page listed each
   disagreement (`docs/r2scan-standard-spec.md` section 9.1). Under policy 1
   the same rule covered +U.

**Reuse:** an MP phase's static is reused only from an earlier phase-diagram
group, and only for the same MP material ID with the same resolved settings
(`settings_key`, so the same recipe policy). BMD matches no structures. The
reuse is recorded with the ID and `settings_key` it matched on
(`reused_from.matched_on`). The BMD compound has no MP ID and is never reused.
Up to v1.11.0 (feb3628), a static was reused on any structure of the same
formula that `StructureMatcher` matched, the BMD compound included.

## Provenance

Each member records, and the review shows: the geometry source (`bmd_run`:
job ID, Desired Output, whether D3 was on in the relaxation;
`materials_project`: MP ID, database version; groups recorded under
selection policy 1 also show their merged duplicate IDs), the
selection basis (MP `energy_above_hull`, rank, cut-off), MP's calculation type
of the task the structure came from when the API returns it cheaply
("not available" otherwise) and the functional of that structure (its
first token, for example r2SCAN or GGA), the spin treatment and any removed
dispersion trigger. Provenance only; none of it filters.

## Gas elements

O, N, H, F and Cl are referenced to their experimental low-temperature solids
at the geometries Materials Project serves. Every diagram containing one
carries this label, facts only (spec section 5):

> r2SCAN single points, no corrections. Gas-element references are
> experimental solid phases at the geometries Materials Project serves. No
> dispersion correction is applied, so the binding between molecules or layers
> is missing from these references.

(Policy 1's label also stated that formation energies toward these elements
are too small in magnitude because PBE overbinds O2; that is a PBE statement
and was dropped with PBE.)

## Where it runs

- `backend/calculations/phase_diagram_recipe.py` (and the registry and
  resolver entries) ship to POWER in the runtime package; POWER runs the static
  with existing generators and modifiers.
- Everything else is in the top-level `phase_diagram/` package (service side):
  `source_run` (unlock), `mp_source` (Materials Project), `selection`,
  `planning` (plan and guard), `groups` (records), `service` (review, submit,
  track, hull), `remote_read` (read-only script run by the remote Python),
  `compatibility` and `hull`.
- Group records: `BMD_API_STATE_DIR/phase_diagram/groups/<uuid>.json`, with
  the ledger's lock and atomic writes.

## Configuration

- `MP_API_KEY` in the service environment and `mp-api` installed. The key is
  never logged, shown or stored; a missing key or package makes the feature
  say plainly that the Materials Project connection is not configured, and
  nothing is submitted. A failed request is reported by kind only.
- `BMD_API_STATE_DIR` (the machine-execution state root) must be configured.

## Limitations

A 0 K hull of the phases calculated: a competing phase that is not
experimentally reported, or that falls outside the 30, is missing and can make
other phases look stable. No temperature, pressure or chemical-potential
effects.
