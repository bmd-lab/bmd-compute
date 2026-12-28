# Phase diagram (first release)

Places a BMD-relaxed compound on the 0 K convex hull of its chemical system.
Design approved by Lee Burton, 18 Dec 2026 ("lets do it my way as simply as
possible as a first release").

## Level of theory

**Spin-polarised PBE single points on BMD-relaxed (possibly PBE-D3) or
MP-relaxed geometries.**

Rationale (Lee Burton): the structures are experimentally reported and were
relaxed at a comparable level of theory, so relative energy errors should be
small enough not to change the phase diagram. It builds on the earlier
workflows rather than replacing them.

Every hull entry gets one PBE static at BMD settings, the hidden Desired
Output `phase_diagram_static` (policy `bmd_compute.phase_diagram_static/1`,
`backend/calculations/phase_diagram_recipe.py`; `methodology.md` section 1):

- the same automatic treatments as the established static (+U policy, SOC
  rule, cutoffs, admission) and the static k-point rule
  `bmd_compute.static_kpoints/1` (Gamma-centred, spacing 0.020 1/A);
- **always Spin Polarised**, by BMD's always-on spin rule (`spin.always_on`),
  with the pymatgen/Materials Project default starting moments on every
  stage, SOC stages included (`methodology.md` section 6; Lee Burton,
  19 Dec 2026). The recipe checks it and refuses a plan with a stage that is
  not Spin Polarised. A static that also receives SOC runs
  noncollinear (`vasp_ncl`): no `ISPIN` is written and the spin polarisation
  is the non-zero vector starting moments. A molecular oxygen solid starts
  ferromagnetic and may converge to a ferromagnetic rather than the
  antiferromagnetic state;
- **never dispersion-corrected**: every dispersion treatment is removed after
  the shared resolution, whichever rule triggered it (the 2D connectivity rule,
  a 0D rule, or a later one); the plan is refused if one remains, and the
  removed trigger is recorded.

No force or stress gating, and no filtering of how the Materials Project
relaxed a structure (GGA, GGA+U or r2SCAN geometries are all accepted). The
+U in the static is BMD's own +U policy.

## Workflow

1. **Unlock.** Phase diagram is locked for a compound until it has a completed
   BMD calculation whose workflow includes the BMD Standard Geometry
   Relaxation (for example Electronic density of states; from BMD standard 3
   Relaxed Energy and Relaxed structure are the r2SCAN standard and do not
   unlock it while the phase-diagram static is PBE, until spec PR 5). The user
   starts from that job ID (`/phase-diagram`, or the link on the finished
   relaxation's results). The final relaxed structure (CONTCAR of the last
   relaxation, or of the geometry the adaptive convergence accepted) is used
   as-is, whether or not DFT-D3 was on in that relaxation.
2. **Competing phases.** Materials Project `summary.search` over every
   subsystem with `theoretical=False`; MP-relaxed structures as served, as-is.
   - Duplicates within a composition are merged with `StructureMatcher`
     (pymatgen defaults); an MP phase matching the BMD compound is replaced by
     the BMD structure.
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
   submits twice. A plan is refused unless it uses the static k-point rule, is
   spin-polarised, has no dispersion and records the recipe policy.
5. **Track** with the existing attempt lookup ("Refresh status").
6. **Hull** once every member has finished or failed: the finished statics
   are read on POWER (read-only), checked for compatibility (recipe policy, no
   `IVDW`, spin-polarised, PBE with PBE_64, the static k-point rule, converged,
   one POTCAR and one +U per element) and combined with pymatgen's
   `PhaseDiagram`. Raw energies, no correction scheme. If the statics that
   pass the per-run checks disagree on +U or on POTCAR for any element (for
   example Fe metal without +U and Fe oxides with MP's 5.3 eV), **no hull is
   built**: the page lists each disagreement and the statics on each side.
   Nothing is dropped silently (Lee Burton, 26 Dec 2026,
   `docs/r2scan-standard-spec.md` section 9.1; until then the majority value
   was kept and the minority excluded, which removed either the metal
   endpoint or every oxide).

**Reuse:** a static is reused only from an earlier phase-diagram group, with
the same recipe policy and resolved settings, on a structure that matches
under `StructureMatcher`.

## Provenance

Each member records, and the review shows: the geometry source (`bmd_run`:
job ID, Desired Output, whether D3 was on in the relaxation;
`materials_project`: MP ID, merged duplicate IDs, database version), the
selection basis (MP `energy_above_hull`, rank, cut-off), MP's calculation type
of the task the structure came from when the API returns it cheaply
("not available" otherwise), the spin treatment and any removed dispersion
trigger. Provenance only; none of it filters.

## Gas elements

O, N, H, F and Cl are referenced to their experimental low-temperature solids
at MP-relaxed geometries. Every diagram containing one carries this label:

> PBE single points, no corrections. Gas-element references are experimental
> solid phases at MP-relaxed geometries. Formation energies toward these
> elements are systematically too small in magnitude (PBE O2 overbinding). No
> dispersion correction is applied, so the binding between molecules or layers
> is missing from these references.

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
