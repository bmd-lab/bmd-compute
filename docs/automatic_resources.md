# Automatic execution resources (R1)

BMD Compute chooses CPUs, memory and walltime for every resource the user
leaves on **Automatic**. This is the default for new calculations in the
browser, and an omitted resource in a machine-API request means Automatic.
Explicit values are kept exactly, subject to the existing validation.

The estimator lives in `backend/calculations/automatic_resources.py`. Policy
`bmd_compute.automatic_resources`, version 4 (v1.11.0 reproduces version 3). The calibration data and the
script that fits it are in `reference/resource_calibration/`. The browser and the machine API
both reach it through `main.resolve_resources_for_workflow`, which is called
from `build_submission_state_from_structure`, so there is one authority. BMD Run
does not estimate resources.

The objective is a conservative, workload-dependent request that a student
without HPC experience can rely on. It is not an optimal prediction and it
carries no statistical guarantee.

Structure searches (USPEX) are outside this policy. They use their own
exclusive-node preset with a required explicit walltime and no estimate
(`StructureSearchResources`; see `docs/deployment.md`, "Structure Searches").

## CPUs and memory

Automatic CPUs are 24, a conservative initial selection rather than a
performance prediction. Automatic NCORE is unchanged (`NCORE = 4` on eligible
stages).

Automatic memory (since version 3) is an empirical upper envelope of the measured
job peak memory, built from the same plan-time descriptors as the walltime:

```text
M = 1 GB + 0.1 GB x ranks + (2.8e-9 X + 6.5e-9 P) x max(1, ranks / 24)
X = k-points x bands x FFT points x (2 for ISPIN = 2 or SOC)     (wavefunctions)
P = k-points x atoms x FFT points                                (projectors, LREAL = False)
```

The 1 GB is the batch-step runner (Python, Custodian, Jobflow), which reached
0.8 GB. The rest was fitted on the job peak memory of 32 PBE jobs: 29 from the
2026-10-16 telemetry, plus the three Au V5 SOC statics of December 2026. On
those jobs, without the runner gigabyte, the envelope is 1.00 to 2.17 times
the measured peak (median 1.29).

| Stage | Request |
|---|---|
| PBE (with spin, SOC, DFT+U or D3) inside the measured range | 1.5 x M |
| PBE outside the measured range: X above 6.2e9, P above 3.4e8, more than 64 atoms or 315 bands, or DOS/band-structure stages | 3 x M (*extrapolated*) |
| HSE06; descriptors unavailable | 128 GB (*fallback*: no memory model measured) |
| r2SCAN and PBEsol (the r2SCAN standard, version 4; since v3.0.0 also the PBEsol phonon and Custom stages, which the PBE model was calibrated on in PBE: r2SCAN spec section 12) | 128 GB (*fallback*), or 1.5 x M of the PBE model for the same cell when that is larger (up to 512 GB): a meta-GGA run needs at least what PBE does |

How the request is built:

- The request is rounded up to a multiple of 8 GB up to 64 GB, and of 16 GB
  up to 128 GB. The smallest request is 8 GB.
- The workflow takes its largest stage. The record holds every stage's model,
  factor, class and reason, and names the deciding stage.
- 128 GB is still the usual largest automatic request. It is the 24-core share
  of a leeburton-pool node (192 cores, about 1 TB). A request goes above it,
  up to 512 GB, only when 1.5 x M itself exceeds 128 GB. The extrapolation
  factor alone never takes a request above 128 GB.
- The memory values a user can choose now start at 8 GB: 8, 16, 24, 32, 40,
  48, 56, 64, 80, 96, 112, 128, 160, ... 512.

What the safety margin covers, and why it is 1.5:

- MaxRSS is sampled every 30 s, so it is a lower bound on the true peak.
- The telemetry ran with NCORE 8, while the current NCORE 4 was chosen for low
  memory.
- The estimator's band count is at or above VASP's.

At 1.5 x the envelope, every request is at least 1.5 times every measured peak,
and is typically 1.7 to 2.5 times. A calculation that exceeds its request ends
as OUT_OF_MEMORY. Rebuild it with a manual memory value.

## Walltime

### Descriptors

For every stage, the estimator reads the stage inputs that Compute generates
for preview, digest and execution: INCAR, KPOINTS, POSCAR and POTCAR symbols.

| Quantity | Plan-time source |
|---|---|
| electrons | `NELECT`, or POTCAR valence (ZVAL, pymatgen POTCAR summary statistics) per species |
| bands | `NBANDS`, or VASP's default rule (spin and SOC aware, using the INCAR MAGMOM), x1.2 for DOS and band-structure stages, rounded up to the band groups of the CPUs and NCORE |
| k-points | irreducible k-points of the automatic mesh from spglib (symprec 1e-5). The full mesh is used with SOC, with ISYM <= 0, or with moments that differ within a species. Explicit and line-mode lists are counted. A stage that sets `KSPACING` and writes no KPOINTS file (the r2SCAN standard) is counted on VASP's Gamma-centred mesh `N_i = max(1, ceil(|b_i| / KSPACING))` (`b_i` with the 2π factor) at 0.22 Å⁻¹, whatever the preview shows (version 4, below). |
| FFT grid | per axis, `4 G_cut abs(a) / 2 pi` from ENCUT and the lattice lengths, rounded up to an even 2-3-5-7-smooth size |
| other | spin, SOC, hybrid functional, DFT+U, dispersion, stage type, relaxation degrees of freedom and NSW, phonon displacement count |

The cost descriptor is:

```text
D = k-points x bands x NG x log2(NG) x (2 for ISPIN = 2 or SOC)
```

Validation against the 2026-10-16 telemetry:

- Electron counts matched the OUTCAR for 13 of 13 compositions.
- The band rule reproduced 78 of 81 stages.
- The descriptors reproduce the recorded grids:
  - Si2: 20 k-points, 32^3 FFT grid;
  - Si64 phonon supercell: 6 k-points, 168 bands, 96^3 FFT grid.

**KSPACING stages (version 4).** The r2SCAN standard's jobs take `KSPACING`
from the previous job's band gap at run time (`methodology.md` section 4), so
the plan cannot know the mesh. They are sized at 0.22 Å⁻¹: the densest mesh
atomate2's `auto_kspacing` can choose, and what it uses when the previous
job's gap is unknown or zero. The record gives the spacing as
`kspacing_sized_at`. Custodian's `dentet` correction can rerun a static on a
mesh up to about 20 % denser; the r2SCAN stages are extrapolated (below),
which covers that. Up to version 3 such stages could not be sized and got the
72 h fallback.

### Calibrated PBE model

The model applies to PBE static, relaxation and phonon-displacement stages inside the calibrated domain:

- D <= 8.5e10;
- at most 315 bands;
- at most 64 atoms;
- at most 9261 k-points.

Version 3 extends the D and k-point limits from 5.5e10 and 343. The new limits
come from the Au V5 SOC statics: Au fcc with the 21 x 21 x 21 full mesh, and the
2-atom finalist with 3888 k-points. Their measured SCF steps took 0.66 to 0.93
of the envelope below, so it holds beyond the telemetry's range. SOC statics on
the static k-point standard (Δk 0.020, full mesh) are now calibrated rather
than extrapolated.

```text
t_step   <= 1.61e-6 x D^0.75 s          (upper envelope over all observed nodes)
stage     = 1.5 x [t_step x (N_scf + 21 + 4 N_ionic) + 30 s] x N_calculations
static    : N_scf = 60, N_ionic = 1
relax     : N_ionic = min(NSW, 3 x degrees of freedom), N_scf = 60 + 20 (N_ionic - 1)
phonons   : N_calculations = Phonopy displacement count
workflow  = sum(stages) + 300 s + 15 %
```

The envelope covers the slowest compute nodes seen in the telemetry (270 and 271).
Node-to-node variability is therefore inside the estimate and no node is assumed equivalent.

In a leave-one-chemistry-out test the model covered 31 of 31 held-out PBE runs from
seven chemistries. The median request was about 33 times the actual runtime.
Relaxations dominate the overestimate, because the number of ionic steps cannot be predicted at plan time.

### Outside the calibrated domain

Stages outside the calibrated domain are clearly identified as conservative fallbacks:

| Class | Applies to | Allowance |
|---|---|---|
| `extrapolated` | PBE outside the ranges above, PBE DOS or band-structure stages, meta-GGA (r2SCAN) and PBEsol, sized on the PBE descriptor until the V0 validation runs measure them | 2 x the model (3 x with more than 64 atoms or 315 bands, because orthogonalisation grows with the square of the bands and D does not contain it); the workflow gets at least 24 h |
| `hybrid_fallback` | HSE06, D <= 2e10 (the range of every completed HSE06 run) | 36 h per stage |
| `hybrid_fallback` | HSE06, D <= 1e11 | 7 days per stage |
| `hybrid_fallback` | HSE06 with SOC, or beyond | 21 days per stage |
| `unknown_fallback` | descriptors could not be determined | 72 h per stage; the workflow gets at least 24 h |

HSE06 is not sized with the PBE model. Its per-step cost did not collapse onto the PBE descriptor in the telemetry.

Not every failure in the telemetry was a walltime failure. Several HSE06+SOC runs were stopped by Custodian's frozen-job handler before they converged. These are numerical or Custodian failures, and a longer walltime does not fix them.

### Request

The estimate is rounded up:

- in 15-minute steps below 24 h, and in whole hours above;
- never below 1 h;
- never above the 100-day limit of the `owner100d` QOS. When this cap applies it is reported.

Requests above 72 h are allowed when the estimate justifies them.

## Coverage

The browser shows which class a calculation's automatic resources fall into,
under the Hardware Specification:

- *Inside the range of measured BMD Compute runs*;
- *Extrapolated*;
- *Conservative fallback*.

It also shows the deciding memory stage and its basis.

| Covered by measurements (calibrated) | Extrapolated (model with a larger margin) | Fallback (no model) |
|---|---|---|
| PBE static, relaxation and phonon-displacement stages up to 64 atoms, 315 bands, 9261 k-points and D 8.5e10 (walltime). Memory additionally needs X up to 6.2e9 and P up to 3.4e8. | PBE beyond those ranges (for example a Si40 PBE static on the static k-point standard, the Si64 static, the α-Fe2O3 static on its 504-k-point mesh, the Bi2Se3 PBE+SOC static, Si216), and PBE DOS and band-structure stages | HSE06 (fixed walltime tiers, 128 GB), r2SCAN and PBEsol memory (128 GB, or the PBE model when larger), and stages whose inputs cannot be sized |
| Measured chemistries: Si (1–64 atoms), MgO, NiO, Au (SOC), Bi2Se3 (PBE relaxation), a magnetic metal (24 atoms), a magnetic oxide (30 atoms, SOC) | | |

### Before and after (24 CPUs, everything Automatic)

| Case | Memory, policy 2 | Memory, policy 3 | Walltime, policy 2 | Walltime, policy 3 | Measured |
|---|---|---|---|---|---|
| Si2 `energy_only` | 32 GB | 8 GB | 1:00:00 | 1:00:00 | Si2 PBE statics: 1.7–2.4 GB, under 1 min |
| Si8 `energy_only` | 32 GB | 8 GB | 1:30:00 | 1:30:00 | Si8 static: 2.0 GB, 14 s |
| Si8 `relaxed_energy` | 32 GB | 8 GB | 16:30:00 | 16:30:00 | Si8 double relaxation: 1.9 GB, 39 s |
| Si40 `energy_only` | 128 GB | 80 GB (extrapolated) | 72:00:00 | 24:00:00 (extrapolated) | none |
| Si64 `relaxed_energy` | 64 GB | 48 GB (extrapolated static) | 198:00:00 | 198:00:00 | Si64 static 4.9 GB / 4.6 min; double relaxation 4.3 GB / 11.5 min |
| Au fcc, PBE+SOC static | 128 GB | 40 GB | 72:00:00 | 10:30:00 | 15.6 GB, 42 min (job 24176016_2) |
| Au2 V5 finalist, PBE+SOC static | 128 GB | 32 GB | 72:00:00 | 9:00:00 | 16.9–18.5 GB, 36–43 min (24176016_3, 24415707) |
| Au fcc `relaxed_energy` (SOC final static) | 128 GB | 40 GB | 72:00:00 | 12:30:00 | see the SOC static |
| α-Fe2O3 `relaxed_energy` (DFT+U, AFM) | 128 GB | 80 GB (extrapolated static) | 105:00:00 | 93:00:00 (extrapolated static) | none; a 30-atom Fe–O SOC static used 7.4 GB |
| NiO `relaxed_energy` (DFT+U) | 32 GB | 8 GB | 4:45:00 | 4:45:00 | NiO8 relaxation: 2.3 GB, 7.7 min |
| Si2 `phonons` (Si64 supercells) | 64 GB | 16 GB | 5:15:00 | 5:15:00 | 6.1 GB, 9.8 min (job 23021014) |
| Bi2Se3 `relaxed_energy` (PBE+SOC final static) | 128 GB | 224 GB (extrapolated) | 305:00:00 | 249:00:00 | none for the SOC static (model peak about 138 GB) |
| Si2 `electronic_dos` (HSE06) | 128 GB | 128 GB (fallback) | 75:00:00 | 75:00:00 | Si2 HSE06 DOS: 4.1 GB |
| USPEX structure search (Au V5) | outside this policy: exclusive or 32 GB shared-node preset, explicit walltime | unchanged | unchanged | unchanged | job 24167502: 1:49:29; each relaxation step at most 0.45 GB per rank × 16 ranks (about 7 GB), three at once, so at most about 22 GB |

Policy 3 removes most of the memory over-request. For the V5 SOC statics it
was about 7x before and is now 1.7x (Au2 finalist) to 2.6x (1-atom Au fcc). It also removes the 72 h floor that made SOC
statics about 100x too long. Two over-estimates remain, both deliberate:

- **Statics** are still about 12–15x the measured time. The estimate assumes
  60 SCF steps, while the Au statics took 12–13; the hardest PBE stage
  measured needed 58 per ionic step. A 1.5x margin and the slowest node's
  per-step envelope add to that.
- **Relaxations** keep their NSW bound of up to 99 ionic steps per relaxation,
  because the number of ionic steps cannot be known at plan time.

`reference/resource_calibration/README.md` proposes the smallest measurement
set that would bring the extrapolated rows into the measured range.

## QOS

Every submission under the BMD Compute account (`power-leeburton-users_v2`) uses
`--qos=owner100d`. It appears in the `#SBATCH` header, on the `sbatch` command
line and in the standalone script example. A submission specification with any
other account carries no QOS. There is no user-facing QOS selector.

Manual walltimes are accepted as `H:MM:SS` with up to four hour digits, up to
`2400:00:00` (100 days).

## Reproducibility

The submission specification records `flow_spec.resource_selection`. It holds the
policy id and version, and for each field its source (`automatic` or `manual`), its value and its basis.
For the walltime it also holds the full estimate: per-stage descriptors, class, allowance and reason.

The plan digest (version 2) covers:

- the QOS;
- the source of each field;
- the recommended walltime and its basis;
- the recommended memory;
- the per-stage classes;
- the automatic-resource policy version.

The browser carries a `planned_resources` value from Build to Prepare and Submit.
If the resources resolved at preparation differ from the ones approved at Build, preparation stops and asks for a rebuild.
For example, this happens when a new policy version is deployed in between. The machine API gets the same guarantee from the ledger-bound plan digest.

Deployment note: attempts registered before this change keep their recorded
plan digest (version 1) and fingerprint. Repeating the identical machine-API
request for such an attempt still works once its submission has started: a
submitted attempt returns its existing job, and an uncertain one is reported as
uncertain and never resubmitted. A historical attempt that has not yet been
submitted (registered or prepared only, or reserved without reaching `sbatch`)
cannot be prepared or submitted under the new policy and fails closed with 409
`plan_changed`; plan it again and use a new attempt ID. A changed request can
never reuse an existing attempt ID.

Policy 3, which replaces the memory brackets with the measured envelope and
extends the walltime's calibrated range, works the same way. Every automatic
plan gets a new digest, and policy-2 attempts that have not yet been submitted
are refused, as below.

Policy 2, which adds the memory brackets, works the same way. Every automatic plan gets a new digest, even where memory stays at 128 GB. Policy-1 attempts that have not yet been submitted are refused: the browser asks for a rebuild, and the machine API returns 409 `plan_changed`. They are never resubmitted with different memory.

## Deferred

The following are deliberately left for later:

- iteration-count and convergence models;
- broader calibration across chemistries;
- CPU scaling and automatic CPU selection;
- memory prediction for hybrid functionals and for more than 24 ranks;
- node characterisation;
- HSE06 and SOC cost models;
- uncertainty calibration and prospective validation.
