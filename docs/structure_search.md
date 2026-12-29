# Structure Search (USPEX) — Design

Status: **experimental.** Planning, preparation, staging, submission,
monitoring and cancellation are implemented behind the machine API; execution
on POWER is off unless `BMD_STRUCTURE_SEARCH_EXECUTION=enabled`, and the browser
page is a preview. Managed scientific execution was accepted for the
shared-node pilot (18 Nov 2026, PI-accepted with a CPU-placement qualification;
analyser result INCOMPLETE EVIDENCE:
`reference/uspex_pilot/execution_validation/ACCEPTANCE_209898bc.md`). The search
methodology (ladder, defaults, resources) stays provisional and is not
validated. Tracking issue: #58.

This document is the single reference for adding USPEX crystal structure
prediction to bmd-compute. It records the design, the lab decisions taken so
far, what was checked on POWER (with the commands that reproduce each check),
what the USPEX 25.0 manual confirms, and what is still open. Implementation
pull requests should refer to this document and update it when they change
something it says.

Conventions in this document:

- **Checked** means run or read and the result recorded here.
- **Inferred** means reasoned from evidence but not directly confirmed.
- **Open** means not yet known.
- Manual section numbers (§) refer to the USPEX 25.0 manual dated
  9 November 2025, installed on POWER at
  `/powerapps/share/rocky9/uspex-25/uspex_manual_english_v2025.pdf`.

## Methods section

A completed search's page shows a publication Methods section, built from
the frozen plan and read-only evidence; see `docs/methods.md`, "Structure
searches". It states that this methodology is provisional and not validated.

## 1. Goal and scope

Let BMD Lab members run USPEX evolutionary structure searches through
bmd-compute, with VASP relaxations on `leeburton-pool`, and send the best
candidates into the existing Relaxed Energy, Phonons and Band Structure
workflows. The final ranking of candidates comes from BMD-provenanced
energies, not from USPEX's search-grade energies.

In scope first:

- fixed composition (`calculationType = 300`), the BMD r2SCAN standard (MP24) on the last three steps (INCAR policy 6)
- VASP for every relaxation step

Later, not in Phases 0–2:

- variable composition (`calculationType = 301`) and convex-hull plots
- MatterSim pre-relaxation steps (bundled with USPEX 25, see §6)
- seeding searches from the lab's database of experimental frameworks

## 2. Decision record

| Date | Decision | By |
|---|---|---|
| 2026-11-01 | Licence: bmd-compute serves only group members on group hardware in the group partition, the same basis on which it runs VASP. Settled. bmd-compute never bundles or uploads USPEX; it calls the cluster install. | BMD Lab |
| 2026-11-01 | Users detach and reattach by job ID, as for every bmd-compute workflow today. | BMD Lab |
| 2026-11-01 | A search that outlives its allocation is continued by a "resume search" action keyed on the original job ID, rerunning USPEX in the parent run directory (an exception to v1's one-directory-per-attempt rule, for searches only; needs BMD policy review, #69). | BMD Lab (direction); review pending |
| 2026-11-01 | INCAR policy: start from looser criteria than BMD standards and tighten over several relaxation steps; the last step must match BMD standards. Details need BMD scientific review (#65). | BMD Lab (direction); review pending |
| 2026-11-01 | Scope: get a VASP-only search working well first. MatterSim and framework-database seeding come later. | BMD Lab |
| 2026-11-01 | Use USPEX 25.0 (Singularity image), not the 10.5 MATLAB-runtime build. | Design, from cluster checks (§5) |
| 2026-11-01 | Run the USPEX master inside a SLURM allocation, never on a login node (the HPC department kills long-running login-node processes). | Design |
| 2026-11-01 | Launch VASP through a file-based bridge from the container to host `srun` steps (§4). | Design; Phase 0 pilot pending (#59) |
| 2026-11-02 | Test system for pilots and the acceptance run: Si, 8 atoms, 0 GPa (expected answer: diamond Si, space group 227). It is the lab's usual quick test. | BMD Lab |
| 2026-11-02 | USPEX's unpacked copy and the sandbox live in `/bmd/shared` (§5.4), group `enginer_leeburton`. | BMD Lab |
| 2026-11-04 | Run USPEX with `whichCluster = -1`. In mode 0 USPEX 25 never runs `commandExecutable` (probe job, §5.6). | Design, from cluster checks (#59) |
| 2026-11-04 | Give the container a UTF-8 locale (`LC_ALL`/`LANG=C.UTF-8`, `PYTHONIOENCODING=utf-8`). With the ASCII locale USPEX crashed with `UnicodeEncodeError` (§5.6). | Design, from cluster checks (#59) |
| 2026-11-02 | `KPAR = 1` in every search INCAR until Phase 0 measures the alternative. One INCAR serves every candidate, and `KPAR` must not exceed the number of irreducible k-points, which can be below 4 for large cells or coarse early meshes. | Design (#75); lab decision pending |

## 3. How USPEX fits bmd-compute

| Area | bmd-compute v1 today | USPEX 25.0 | Consequence |
|---|---|---|---|
| Input | one `pymatgen.Structure` | composition (`atomType`, `numSpecies`), pressure, atoms-per-cell range | new entry point and spec (#64) |
| Size | stage list fixed at build time | adaptive: `initialPopSize` + `populationSize` × generations, early stop via `stopCrit` | required explicit walltime; no automatic estimate |
| Control process | `run_job.py` inside the sbatch allocation | one long-running master (`./uspex`, §2.7) that polls every `sleepSeconds` | master runs inside the allocation |
| VASP inputs | generated by BMD policy; free-form INCAR rejected | `Specific/INCAR_1..N` copied verbatim to every candidate; KPOINTS from `KresolStart` (one value per step, units 2π Å⁻¹, §4.8) | BMD generates the INCAR ladder (#65) |
| Error handling | Custodian; an unconverged stage fails the workflow | no Custodian; poor relaxations are scored and discarded by the search | Custodian's `tet`/`dentet` and `KspacingMetalHandler` corrections on steps 3–5, run by the launch bridge (INCAR policy 6); otherwise poor relaxations are discarded |
| Restart | a rerun is a new attempt in a new directory | rerun in the same folder continues; each restart writes `results2/`, `results3/`, … (§3.2, §4.7) | resume exception (#69); parsers read every `results*/` |
| Outputs | final-stage VASP files parsed remotely | `results*/Individuals`, `BESTIndividuals`, `gatheredPOSCARS`, `goodStructures_POSCARS`, `OUTPUT.txt` | new parser (#62) |
| Cancel | no cancel route | — | cancel for searches (#69) |

What can be reused unchanged: `RemoteRunner`, the verified runtime package
upload, the submission ledger and idempotent submission, SLURM-state
monitoring, the remote result-parser pattern, and the Plotly line-plot
renderer.

## 4. Architecture (option A with a launch bridge)

One exclusive-node SLURM job per search attempt:

```
sbatch (-N 1 --exclusive --mem=0, owner100d, explicit walltime)
  run_job.py (host)
    ├─ singularity exec -B /bmd <sandbox> /opt/uspex/uspex      USPEX master
    │    whichCluster = -1, numParallelCalcs = 4, UTF-8 locale
    │    commandExecutable (one line per step) = sh bmd_bridge.sh <step>
    │       bridge script: write request file → wait for done file
    └─ launch loop (host): request → srun --exact --mpi=pmi2 -n 48 --mem=<M> vasp_std
                                     in that CalcFold → write done file
```

Why the bridge: USPEX 25 runs only inside its Singularity image (it needs
glibc 2.35; §5), and the image has no `srun`, no SLURM configuration and no
`python3`. The bridge needs only `sh`, `flock`, `timeout` and `sleep`, which
the image has.

Why this works with USPEX (checked in the manual):

- `whichCluster`: −1 = local run without job submission; 0 = local run with
  strict CPU core control (each relaxation on its own cores, `coresPerJob`);
  0 is the default (§2.8, §4.8). `numParallelCalcs` "now works for
  whichCluster = 0 as well" (§2.8). **On POWER only −1 works** (§5.6): in
  mode 0 USPEX 25 never runs the command.
- `commandExecutable` takes one shell command per relaxation step, run in the
  calculation folder; USPEX waits for it and then reads the VASP output (§4.8).
- `whichCluster = 1` (local submission) is not usable in the container: it
  needs an ssh server on the local machine and Python job scripts (§6.8.1).
- USPEX's own core control is not used (mode −1); SLURM places the VASP
  ranks.
- `numParallelCalcs` must always be set explicitly: §4.8 gives its default as
  1, §2.8 says it auto-detects available cores, which on a 192-core node could
  mean 192 concurrent relaxations.

Why 4 × 48 ranks (inferred, to be measured): the lab's VASP benchmarks
measured four concurrent 48-rank PBE jobs at 2.09× the throughput of one
192-rank job, but on a 3-atom Sc₂C cell with 65 irreducible k-points. USPEX
candidates are larger cells with varying k-point counts, so Phase 0 measures
4 × 48 against 8 × 24 on a real search.

Intel MPI: set `I_MPI_DEBUG=4` and never set `I_MPI_PIN_DOMAIN` (in the lab's
benchmarks it silently overrode the processor list and placed concurrent jobs
on the same cores).

Launch mode (a single config value; the Phase 0 pilot picks the default):

- `srun_steps`: `srun --exact --mpi=pmi2 -n 48 --mem=<M> vasp_std`. SLURM
  places the cores. The lab's benchmarks did **not** use this path.
- `mpirun_pinned`: the host launcher knows each request's slot, so it can pin
  each slot to a fixed core list balanced across the two sockets (for 4 × 48:
  `0-47`, `96-143`, `48-95`, `144-191`) and run `mpirun -n 48 vasp_std` with
  `I_MPI_PIN_PROCESSOR_LIST` set, `I_MPI_PIN_DOMAIN` unset and
  `I_MPI_HYDRA_BOOTSTRAP=fork` (no SLURM step on a single node). This reuses
  the `mpirun` path the benchmarks measured and does not depend on SLURM step
  behaviour (inferred, not yet tested on POWER).

Without explicit pinning, Intel MPI jobs of 96 ranks or fewer land on cores
0..N-1, inside one socket; the partition's default memory is 1 GB per job, so
an exclusive job always needs `--mem=0`.

Rejected alternatives:

- **One sbatch per relaxation** from a driver job: scales beyond one node, but
  child jobs are invisible to bmd-compute's one-job-per-attempt monitoring and
  can be orphaned. Possible later for searches larger than one node.
- **USPEX master on the bmd-compute web VM** (`whichCluster = 2`): puts a
  long-lived scientific process on the web host, which has a single Uvicorn
  process with no durable state.
- **Binding host `srun`, SLURM libraries, `/etc/slurm` and munge into the
  container**: depends on host library versions; more fragile than the bridge.

## 5. USPEX on POWER: checked facts

All checks run on 2026-11-01 from a login node and compute nodes of
`leeburton-pool`. Commands are given so anyone can repeat them.

### 5.1 Installs

| Install | Location | Notes |
|---|---|---|
| `uspex-25` module | `/powerapps/share/rocky9/uspex-25/` | `uspex_25.sif` (Singularity image), `uspex` (self-extracting file), `uspex25.def` (image recipe), the 25.0 manual |
| `USPEX-10.5` module | `/powerapps/share/rocky9/uspex-10.5` | MATLAB runtime (`MCRROOT`); not used |

```bash
module avail 2>&1 | grep -i uspex
module show uspex-25
cat /powerapps/share/rocky9/uspex-25/uspex25.def
```

The image recipe is Ubuntu 22.04 plus `libgomp1` and coreutils, with the same
`uspex` file copied to `/opt/uspex/uspex`. Its `%environment` resets `PATH`.
Loading the `uspex-25` module also activates a conda/Singularity environment;
bmd-compute should call Singularity and the image by full path instead.

### 5.2 The `uspex` self-extracting file

- POSIX shell script with a gzip tar payload; banner "USPEX v25.0, 11 November
  2025"; `PAYLOAD_SHA256=fc4a08e65ffc5f4fc3b45cb058de2cd54731ab2c191123aac8a3c69e87e95c8c`.
- Unpacks once, under an `flock` lock, to `$XDG_CACHE_HOME/uspex_sfx/<sha>/`
  (default `~/.cache/uspex_sfx`, fallback `/tmp/uspex_sfx_$USER`), marks it
  `.ready`, then runs `uspex_core/uspex`. Later starts skip unpacking.
- Unpacked size 2.0 GB; unpacking took about 54 s onto `/bmd` (NFSv4).
- Home quotas are too small: the unpack fails with "Disk quota exceeded".
  Use group storage under `/bmd` and set `XDG_CACHE_HOME` for the USPEX
  command only.
- If an unpack is interrupted after the final `mv` but before `.ready`, the
  next run moves a fresh copy *inside* the old folder and fails; delete
  `uspex_sfx/<sha>*` and unpack again. bmd-compute should unpack once at
  environment setup and only check `.ready` at job start.

```bash
head -c 20000 /powerapps/share/rocky9/uspex-25/uspex | strings -n 3 | head -80
```

### 5.3 Host vs container

Directly on a Rocky 9.7 compute node the unpacked program fails:

```
uspex_core/uspex: /lib64/libm.so.6: version `GLIBC_2.35' not found
```

Inside the image it starts (glibc 2.35). Run in an empty folder it does not
report a missing `INPUT.txt`; it starts the algorithm and crashes with an
`IndexError` in `calculate_formation_energies`. bmd-compute must always write
a complete, validated `INPUT.txt`.

"Complete" means every keyword bmd-compute relies on
(`backend/structure_search/input_writer.py`: composition, cell sizes,
population, generations, stopping criterion, optional seed, pressure, the
ladder's `abinitioCode` and `KresolStart`, and the execution settings).
Keywords it does not write take USPEX 25.0's defaults; in particular the
variation-operator fractions (the `frac…` keywords) are USPEX 25.0's
defaults. The `input_writer` docstring's "never leaves a
value to a USPEX default" refers to the keywords it writes; correcting that
docstring changes the runtime package digest, so it waits for a `backend/`
change.

Tools inside the image: `sh`, `bash`, `flock`, `timeout`, `sleep`, `tail`,
`awk` present; `python3` and `srun` missing.

```bash
srun -p leeburton-pool -N 1 -n 1 -t 00:10:00 bash -lc 'module load uspex-25 >/dev/null 2>&1; singularity exec -B /bmd "$USPEX_SIF" sh -c "for c in sh bash python3 flock timeout sleep tail awk srun; do printf \"%-8s \" \$c; command -v \$c || echo MISSING; done"'
```

### 5.4 Sandbox

Singularity 3.8.6 converts the SIF to a temporary sandbox on every start.
USPEX is one long-running process, so this costs once per allocation; a
prebuilt sandbox is a convenience. `singularity build --sandbox` fails
("unsquashfs not found", although `unsquashfs` is in the module's mamba
environment). A sandbox built by hand works:

```bash
srun -p leeburton-pool -N 1 -n 1 -t 00:30:00 bash -lc 'module load uspex-25 >/dev/null 2>&1; cd /bmd/shared && singularity sif dump 4 "$USPEX_SIF" > uspex25.sqfs && unsquashfs -d uspex25_sandbox uspex25.sqfs && rm uspex25.sqfs'
```

(Partition 4 is the squashfs partition listed by `singularity sif list`.)

Shared layout (set up 2026-11-02, group `enginer_leeburton`):

- `/bmd/shared/uspex25_sandbox`: the sandbox, group-readable.
- `/bmd/shared/uspex_cache/uspex_sfx/<payload sha>/`: the unpacked
  program, group-readable. Run USPEX with
  `XDG_CACHE_HOME=/bmd/shared/uspex_cache`.
- `uspex_cache/` and `uspex_cache/uspex_sfx/` are **group-writable with
  the setgid bit** (`chmod g+ws`). On every start, before it checks whether
  it is already unpacked, the start-up script creates and removes a lock
  file in `uspex_sfx/`. It also checks that `uspex_cache/` is writable; if it
  is not, it falls back to `/tmp/uspex_sfx_$USER` and unpacks the 2 GB
  again. (From reading the script; not yet tested as another user.)

Checked from the shared location: USPEX starts in about 19 s (no unpack),
and no `/tmp/uspex_sfx_*` is created. The same command run as `bmdguest`
is still to do:

```bash
srun -p leeburton-pool -N 1 -n 1 -t 00:05:00 bash -lc 'module load uspex-25 >/dev/null 2>&1; cd "$(mktemp -d)"; time SINGULARITYENV_XDG_CACHE_HOME=/bmd/shared/uspex_cache singularity exec -B /bmd /bmd/shared/uspex25_sandbox /opt/uspex/uspex 2>&1 | grep -E "Loading|Error|error" | head; ls /tmp | grep uspex_sfx'
```

(An `IndexError` is expected there: the folder has no `INPUT.txt`. A
`dateutil/zoneinfo` "No such file" warning also appears; it looks harmless,
but log timestamps should be checked in the pilot.)

Using the SIF directly needs `unsquashfs` on `PATH` for the per-start
conversion; on POWER it is only in the `uspex-25` module's mamba
environment. The launch code therefore uses the sandbox (see the review on
#73).

### 5.5 Other cluster facts relevant here

- SLURM 26.05.5 (`srun --exact` supported). Step test on 2026-11-02
  (`reference/uspex_pilot/steptest_small.sbatch`, #59): four concurrent
  `srun --exact` steps **without** `--mem` ran one after another; **with** a
  per-step `--mem` they started together on separate cores, each task bound
  to one core. Every concurrent step therefore needs an explicit `--mem`.
  `sbatch` from inside a job is allowed.

- Compute nodes run Rocky Linux 9 at different minor releases (9.5 and
  9.7 seen). All Rocky 9 releases ship glibc 2.34, so USPEX 25 needs its
  container on every node (inferred, not checked node by node).
- `intel/rocky8-oneAPI-2023` and `vasp/rocky8-intel-6.4.1`, which
  `backend/config.py` loads, still load on Rocky 9 nodes:
  `vasp_std` is `/powerapps/sources/rocky8/vasp.6.4.1/bin/vasp_std` with no
  missing libraries (checked 2026-11-02, #59).
- Node types (lab hardware inventory, 30 Jul 2026, and `lscpu` on 4 Nov):
  compute-0-269, 270, 370 and 371 (and probably 271 and 369) are AMD EPYC
  9654 (Zen 4), NPS1: two NUMA domains, one per socket, **socket 0 = CPUs
  0–95, socket 1 = CPUs 96–191** (checked with `lscpu`), about 1 TB. The
  `mpirun_pinned` core lists (0-47, 96-143, 48-95, 144-191) assume this
  numbering. `compute-0-332` and `compute-0-333` are EPYC 9655 (Zen 5),
  NPS4 with 8 domains of 24 cores; they were not part of the lab's VASP
  benchmarks, and searches exclude them (`--exclude=compute-0-[332-333]`).
  SLURM feature tags do not distinguish the two types.
- Strings inside the USPEX 25 program show that `commandExecutable` and
  `coresPerJob` take one value per relaxation step (error text: "number of
  commandExecutable entries is not equal to the number of steps").

### 5.6 Launch checks (4 Nov 2026, #59)

A 4-core probe job (`reference/uspex_pilot/probe/probe.sbatch`) ran USPEX
with a dummy relaxation command that only records how it is called, then
4-rank VASP without USPEX:

- `whichCluster = -1`: USPEX runs `commandExecutable` as `sh run_local.sh`
  from inside each CalcFold (`Calculation/Calcfold_<system>_<step>`),
  `numParallelCalcs` at a time, with the full container environment.
- `whichCluster = 0`: USPEX never runs the command, also when a host loop
  makes `run_local.sh` executable (USPEX writes it without an execute bit,
  but that is not the cause).
- With the container's default ASCII locale (`LC_ALL=C`, `--cleanenv`),
  mode −1 crashed during set-up with `UnicodeEncodeError`; a UTF-8 locale
  fixes it.
- `SINGULARITYENV_*` variables reach the container under `--cleanenv`.
- `srun --exact --mpi=pmi2 -n 4 --mem=8G vasp_std` and `mpirun -n 4
  vasp_std` both start 4 real ranks on separate cores and give the same
  energy (Si8, F = −42.483167 eV).

The Si8 pilot through the bridge (`reference/uspex_pilot/si_bridge/`, mode
−1, `srun_steps`, 2 relaxations × 4 ranks in an 8-core job) then ran to
completion in 38 minutes: 4 generations, 35 individuals, all 105
relaxations with status 0, no failed tasks. The best structure (individual
35, −43.2799 eV per 8 atoms, 20.46 Å³/atom) is **diamond Si**: USPEX lists
it as space group 1, but spglib gives Fd-3m (227) at symprec ≥ 0.05 and
pymatgen's StructureMatcher matches ideal diamond (RMS 0.0004). Its output
is in `reference/uspex_pilot/si_bridge/sample_results1/`, whose README
describes the real file format (it differs from the manual: see there).

## 6. VASP policy for searches (to be reviewed, #65)

Superseded by INCAR policy 6 ("The MP24 ladder" below); kept as the history of
the first proposal.

USPEX 25.0 manual recommendations (§3.1): 4–5 relaxation steps; ISIF 4 in
steps 1–2, ISIF 3 in steps 3–4 with ENCUT raised 30–40 %, a final
single-point step (ISIF 2, NSW 0); EDIFF 1e-2 → 1e-4 and EDIFFG 1e-1 → 1e-3;
IBRION 2 (POTIM 0.02) far from a minimum, IBRION 1 (POTIM 0.3) near one;
Methfessel–Paxton smearing (ISMEAR 1) for every system, SIGMA 0.10 → 0.05,
because many sampled structures are metallic. Pressure is set only by
`ExternalPressure` in `INPUT.txt`; do not put `PSTRESS` in the INCARs (§4.1).
The enthalpy is taken from the last step (§4.8, `abinitioCode`).

Proposal to review against BMD standards (`docs/methodology.md`; the ladder
itself is in #74, which also carries #65):

- Since #78 (BMD Standard Geometry Relaxation v1), BMD's relaxation cutoff
  is species-dependent: `ENCUT = ceil(1.3 × max ENMAX / 50) × 50`, from the
  versioned `backend/calculations/potcar_enmax_PBE_64.json`, without
  `ADDGRID`; a static after a relaxation uses `max(620 eV, that cutoff)`.
  Following the lab's direction that the last steps match BMD standards,
  the volume-changing steps (ISIF 3) use that rule and the ranking single
  point `max(620, rule)`; the composition is fixed per search, so this is
  still one INCAR set for every candidate. Fixed-volume early steps may use
  a lower cutoff, never below max ENMAX (for Si8: 250 / 350 / 620 eV
  instead of 430 / 580 / 620).
- The last step sets the ranking energy and must match BMD standards.
  Decided 16 Dec 2026 (INCAR policy v4): it is the BMD Static standard:
  BMD's Static Energy INCAR as generated, tetrahedron smearing
  (`ISMEAR = -5`), `KresolStart` 0.020 (BMD's static k-point rule). It
  replaces the Gaussian `SIGMA = 0.05` single point on the relaxation mesh,
  which mis-ranked fcc Au by about 12 meV/atom in the pilot.
- Nothing structure-dependent: `ISPIN = 1`, fixed `KPAR` (safe for few
  k-points; measured in Phase 0), `NCORE = 4`, no MAGMOM or NBANDS.
- `LWAVE = .FALSE.`, `LCHARG = .FALSE.`
- POTCARs from the shared `PBE_64` repository, same choice as the rest of
  bmd-compute, written as `Specific/POTCAR_<El>`.

ENMAX of BMD's POTCARs (PBE_64 on POWER, checked 4 Nov against the atomate2
`RelaxSetGenerator` symbol table): only `Li_sv` (499.034 eV) and `He`
(478.896 eV) exceed 430 eV, the fixed early-step cutoff first proposed in
#75; every other symbol BMD uses (including `Na_pv`, `Mg`, and the standard
B, C, N, O, F, H) is at or below it. An ENMAX-based early cutoff removes
the problem; #74 also refuses any step whose ENCUT is below a search's
largest ENMAX.

Gap: the Relaxed Energy workflow has no pressure setting, so hand-off of
candidates from searches at non-zero pressure is not yet consistent.

MatterSim (later): `abinitioCode` 0 selects built-in MatterSim relaxation
(§2.8, §4.8), so a mixed ladder (MatterSim steps first, VASP after) is
possible. Out of scope until the VASP-only path works.

## 7. Sizing (illustrative)

Upper bound on VASP runs ≈ (`initialPopSize` + `populationSize` ×
(generations − 1)) × relaxation steps. Example: 20 per generation,
50 generations, 4 steps → about 1,000 structures and 4,000 VASP runs. At 4
concurrent relaxations, wall time ≈ 250 × the time of one structure's
relaxation chain, plus idle time at the end of each generation: about 5 days
at 30 min per chain, about 3 weeks at 2 h. Searches usually stop earlier via
`stopCrit`. Surviving structures **are** recalculated: each generation adds
them again as `keptBest` individuals (the Si8 pilot ran 8 + 3 × 9 = 35
individuals for population 8, i.e. 105 relaxations). Measured: the Si8
pilot (8 atoms, 3 steps, 2 × 4 ranks) took about 10–60 s per relaxation and
38 minutes in total.

## 8. Phases and work items

| Phase | Issue | Content |
|---|---|---|
| 0 | #59 | Manual pilot on POWER (no code) |
| — | #60 | CI checks and PR template |
| — | #61 | This document and the pilot scripts |
| 1 | #62 | USPEX results parser |
| 1 | #63 | Import results and hand off candidates |
| 2 | #64 | Search spec, admission, `INPUT.txt` writer |
| 2 | #65 | INCAR ladder and POTCAR mapping (BMD scientific review) |
| 2 | #66 | Launch bridge and host launch loop |
| 2 | #67 | Resources, environment and runtime checks (execution policy) |
| 2 | #68 | Browser entry point, progress and results pages |
| 2 | #69 | Resume by job ID and cancel (BMD policy review) |
| 2 | #70 | Live acceptance search on POWER |

### Submitting from the website

Students submit a search from the website; the machine API is the admin and
agent route. The flow (`compute_api/structure_search_browser.py`, routes in
`main.py`):

1. **Plan** (`POST /predict`): the plan, its digest and the BMD Compute
   commit. Nothing is written.
2. **Review** (`POST /predict/review`): the exact SLURM resource request
   (account, partition, QOS, nodes, ranks, walltime) and its
   `resources_sha256`, the submission limits and anything that stops the
   search being submitted now. Nothing is written or sent to POWER.
3. **Submit** (`POST /structure-searches`, with the acknowledgement box
   ticked): the plan digest and the resource digest the user saw are checked
   again, then the search is prepared locally and, in the background, staged,
   promoted and submitted with the machine API's own functions under the
   principal `browser:structure_search` (the same ledger, evidence and
   `sbatch`-at-most-once lifecycle as a machine-API attempt).
4. **Monitor** (`/structure-searches/{id}`): job ID, last observation,
   *Refresh from POWER* (read-only, at most once a minute), *Cancel Search*
   (with a confirmation box), and for a completed search *Fetch Results*:
   the USPEX tables (`search/resultsN/Individuals`, `BESTIndividuals`,
   `Parameters.txt`, `good_structures_POSCARS`, `gatheredPOSCARS`) are read
   from POWER (read-only, bounded) and summarised as ranked candidates
   (`results.summarise_search`). The /predict page lists recent website
   searches.
5. **Finalists** (`compute_api/structure_search_browser_finalists.py`):
   fetching the results also selects the finalists
   (`finalists.select_finalists_from_search`) and plans each one's final
   static locally (`phase_diagram.planning.plan_member`, Desired Output
   `phase_diagram_static`: BMD's Static Energy without dispersion, SOC and the
   other treatments as BMD applies them). Nothing is submitted then. The page
   lists the finalists, their search ΔE and each static's cores, walltime and
   core-hours; *Submit Finalist Statics*
   (`POST /structure-searches/{id}/finalists/confirm`, with a confirmation
   box showing the total core-hours) submits one ordinary calculation per
   finalist with the calculation path's own `execute_attempt`, under the same
   principal, labelled `campaign = uspex_finalists`, with an attempt ID derived
   from the search and the finalist, so a repeated or resumed submission never
   runs `sbatch` twice for a finalist. A failed finalist submission is
   recorded and not retried. *Refresh Finalists*
   (`POST /structure-searches/{id}/finalists/refresh`, read-only) reads each
   finished static from POWER: its final energy per atom, the energy relative
   to the lowest finalist, a check that no `IVDW` was set, and for an SOC static
   the moment check (`finalists.soc_moment_check`) on its OSZICAR and OUTCAR.

   The finalist step is triggered by the user, not automatically: the website
   has no background process that sees a search finish, and the number of
   finalists, and so the cost, is known only after the search, so the user
   confirms it as they confirmed the search. Planning refuses a finalist whose
   ordinary Static Energy would apply SOC and whose phase-diagram static would
   not. Finalist statics are ordinary calculations, not searches.

**Submission limits (BMD Lab policy D-034, v0.3.5), enforced on the server:** a
search submitted through the website is the student's own submission (L6.6),
so the D-007 autonomous-agent limits do not apply. The website refuses a
walltime above 10 days (240:00:00) per search and sets no cap of its own on
concurrent searches or nodes (POWER and SLURM allocate, L6.2); no automatic
retry. A
failed submission is shown with the step and reason; *Continue Submission*
is the user's explicit choice and resumes the same attempt from its ledger
state, never running `sbatch` twice.

**Production gate:** `BMD_STRUCTURE_SEARCH_EXECUTION=enabled` (the same
switch as the machine API's search writes; see `docs/deployment.md`). The
website never needs the machine API opened to non-loopback clients.

### Browser entry point (#68)

The front page offers **New structure** next to Relaxed structure, Phonon
band structure, Electronic band structure and Electronic DOS. New structure
asks only for a chemical formula (`/predict`); cell-size range, generations
and walltime are optional overrides in a collapsed Advanced panel. Pressure
is not offered: searches run at ambient pressure.

**Zero-pressure limitation.** Every search is planned, admitted and run at
`ExternalPressure = 0` (admission policy v2). The earlier preview form had a
*Pressure (GPa)* field; it was removed because no plan can carry a non-zero
pressure: admission refuses it, the INCARs never set `PSTRESS`, the Relaxed
Energy workflow that would refine candidates has no pressure setting, and the
execution analyser establishes USPEX's listed energies as F only at zero
pressure (at non-zero pressure USPEX lists enthalpies). Searches at pressure
need a separate methodology decision.

The page shows the plan; **Review and Submit** leads to the confirmation step
(see "Submitting from the website" below). The plan is built from the
authoritative search specification, not from its own copies:

- defaults: `spec.default_search_spec` and `spec.search_defaults_record`
  (policy `bmd_compute.structure_search_defaults` v4, **provisional**);
- scope and limits: `admission.require_admissible_search` (v4);
- ladder roles, cutoffs and validity criteria: `incar_policy`.

It distinguishes the USPEX search (search-grade screening and ranking) from
the finalists: every candidate within 5 meV/atom of the lowest, none grouped
by BMD (finalist selection policy 2, 28 Dec 2026; no fixed count; a warning above 10, never truncated), each given the
ordinary BMD Compute Static Energy of its structure at the search geometry, SOC
included and dispersion removed (`finalists.select_finalists_from_search`;
on the website the user confirms their submission, step 5 above).

### The MP24 ladder (admission v5, INCAR policy 6)

Since INCAR policy 6 (BMD standard 3, r2SCAN spec PR 6; Lee Burton's
decisions Q-D1 to Q-D4 of 27 Dec 2026) a search runs the MP24 r2SCAN standard
that every ordinary BMD calculation runs (`backend.calculations.r2scan_standard`,
atomate2 0.1.5's MP24 jobs), after two cheap USPEX screening steps. The table
and the full rules are in the `incar_policy` module docstring:

| Step | Source | Mesh |
|---|---|---|
| 1–2 | the USPEX manual's INCAR_1 and INCAR_2, with PBEsol (`GGA = PS`) and the early cutoff on the MP24 POTCARs' ENMAX | USPEX `KresolStart` |
| 3 | MP24 PBEsol pre-relaxation (`MP24PreRelaxMaker`'s INCAR) | `KSPACING` 0.22 |
| 4 | MP24 r2SCAN relaxation (`MP24RelaxMaker`'s INCAR) | `KSPACING` from step 3's gap |
| 5 | MP24 r2SCAN static, without its output-only flags (ranking) | `KSPACING` from step 4's gap |

Steps 3–5 are read from the input set generator BMD's ordinary calculations
use, never retyped. The search sets `NCORE`, `KPAR` (1 on steps 1–3, 4 on
steps 4–5), `LWAVE`/`LCHARG` off and `ISPIN = 2` on every step. No step
carries DFT+U, DFT-D3 or SOC: the MP24 standard has neither +U nor
dispersion, and SOC reaches finalists only (lab decision, 16 Dec 2026).
POTCARs are MP24's own table (`MP24RelaxSet.CONFIG["POTCAR"]`,
`structure_search.potcar`), with ENMAX from
`backend/calculations/potcar_enmax_PBE_64_mp24.json`.

The launch bridge adds what depends on the candidate
(`screening_and_ranking.per_candidate` in the plan):

- **`MAGMOM`** on every step: MP24's start moment of each element (pymatgen's
  PBE64Base table) for each of the candidate's atoms. POSCAR species must
  match the plan's element order.
- **`KSPACING`** on steps 3–5. USPEX's `KPOINTS` is renamed
  `KPOINTS.bmd_uspex` first, because VASP reads a KPOINTS file in preference
  to `KSPACING`; its hash is recorded. Step 3 gets 0.22. When step 3 or 4
  counts, the bridge runs `bridge/kspacing_check` (pymatgen, in a child
  process): it builds the next step's MP24 input set with this run as
  `prev_dir`, as atomate2 does between jobs, so the gap rule
  (`MP24RelaxSet.kspacing_update`: 0.22 for a metal, rising to 0.44 at a
  4.5 eV gap and 0.5 above) is pymatgen's own. It reads copies of this run's
  `vasprun.xml` and `OUTCAR` only (a reused CalcFold can hold an earlier
  candidate's withheld `OUTCAR.bmd_invalid.*`). The result is left in the
  CalcFold as `bmd_kspacing_step{N}.json` and read, then removed, when step
  N starts. When the check did not complete (no usable record), the step
  runs at 0.22, MP24's mesh without a previous gap, and the step's evidence
  records the fallback and why (Q5, Lee Burton, 28 Dec 2026; up to v1.11.0,
  feb3628, such a step was refused with status 126). Both checks run to
  completion within the job's walltime (v1.11.0 stopped them after 600 s).
- **Custodian's corrections** on steps 3–5 (Q-D2, Q-D4). After each run the
  bridge runs `bridge/custodian_check`: Custodian's own `VaspErrorHandler`
  (the `tet` and `dentet` errors only, reading the run's own log) and
  `KspacingMetalHandler`, taken from BMD's Custodian handler list and
  filtered. Every firing handler is corrected in one pass, as
  `Custodian._do_check` does; Custodian backs the run up to
  `error.N.tar.gz` and rewrites the INCAR. The bridge moves the backups to
  `<search>/bmd_step_corrections/<id>/run<N>/`, removes the run's outputs
  from the CalcFold and runs VASP again in it, with a new log
  (`<id>.run<N>.log`), until no handler fires. A correction Custodian cannot
  make, or reaching atomate2's maximum of 5 corrections, ends the step with
  status 125 and its outputs withheld, as Custodian ends the job. A check
  that does not complete, or a backup that cannot be archived, is recorded
  `not_completed`: no correction is applied and the step finishes on VASP's
  own status (Q5; up to v1.11.0 this also gave 125). Every
  check is recorded in `<CalcFold>/bmd_corrections.jsonl`, the journal and
  the step's evidence record. Custodian stops a run as soon as the DENTET
  warning appears; the bridge sees it when VASP ends, so the corrected
  settings are the same and one run's time is lost. `LargeSigmaHandler` and
  Custodian's other handlers are not reproduced.

The bridge's checks keep its heartbeat fresh while they run. A step's
corrections all happen within one bridge request, so a step that is rerun
takes longer for USPEX to wait on.

Gap-dependent meshes mean candidates of one composition can be ranked on
different meshes (a metal at 0.22, an insulator at up to 0.5). MP24 does the
same in the Materials Project's own data; it is the method Lee signed.

History: INCAR policy 4–5 (v1.11.0, feb3628, and earlier) ran PBE with the
USPEX manual's INCAR_1–3, BMD's Geometry Optimisation pass-1 INCAR on step 4
and BMD's Static Energy on step 5 (`KresolStart` 0.020, tetrahedron
smearing), with BMD's composition-level treatments (spin, DFT+U; SOC on step 5
in versions 2–3) in `screening_and_ranking.bmd_treatments` and, in version 5,
per-candidate DFT-D3 on step 4. Plans and evidence of those searches keep
their own records; the readers of those records stay.

Not yet verified on POWER: the MP24 ladder under the bridge (USPEX 25.0
reading MP24 steps' outputs, `KSPACING` with USPEX's KPOINTS set aside,
Custodian's reruns), and the memory and walltime of these searches.

### Candidate validity (USPEX integration step 2)

VASP stops at `NELM` or `NSW` without an error, so a zero exit status does
not mean a step converged. After every relaxation step the host launcher
classifies the result (`backend/structure_search/step_validity.py`) by the
lab's stage-specific rules (methodology section 10, step validity policy
2) as `valid`, `not_assessed`, `invalid_convergence`, `execution_failed` or
`invalid_evidence`. Only VASP's exit status and a readable `vasprun.xml`
are read; `not_assessed` (BMD's own check failed, or no rule for the step)
counts like `valid`, and such a step is reported to USPEX with status 0.
Otherwise the bridge exits 118 (not converged, or a missing or non-finite
energy), 119 (`vasprun.xml` missing, empty or unreadable) or VASP's own
status, and the files USPEX reads are archived under
`<search>/bmd_step_validity/<id>/` and renamed `<name>.bmd_invalid.<id>` in
the CalcFold. Every verdict is appended to `<CalcFold>/bmd_step_validity.jsonl`
and the launcher journal, and the done file carries `validity=` and
`reason=`. The check is on by default (`LauncherSettings.step_validity`);
`--no-step-validity` exists only for transport pilots. The launcher's Python
needs pymatgen for it.

Before the check, the launcher journals `srun_returned` for the step: its
return code, the wall-clock and monotonic times at which the launcher
observed `srun`'s exit and the monotonic seconds since `srun` was started
(`started_step` records `popen_time` and `popen_monotonic`; both events name
the launcher instance); the evidence record keeps the same values. This is the
launcher's observation, at most one poll interval late, not the moment SLURM
released the step's CPUs. The execution analyser uses it only to establish
sequential CPU reuse (`reference/uspex_pilot/execution_validation/README.md`).

**Checked on POWER (6 Nov 2026, SLURM job 23406856):** the validity probe
(`reference/uspex_pilot/validity_probe/`) ran the real USPEX 25.0 through
the production bridge and launcher on Si8 (population 4, 2 generations,
26 VASP calls, 43 min 37 s). One step-2 relaxation was made electronically
non-convergent (`NELM = 3`) and one step-3 relaxation was reported as VASP
exit 7. The bridge reported them to USPEX with status 118 and 7 and withheld
their files; USPEX logged "Task failed on step …", stopped each candidate's
chain at that step, did not run it again, and did not list it in
`Individuals` (no stale energy from an earlier step). The master exited 0
and listed both generations; the runtime check passed; jobflow and atomate2
were not imported. Generation 1 kept only its two valid candidates: USPEX
did not replace the rejected ones. Not observed: status 119 (evidence
missing or malformed), and whether the exit status alone, with the files
left in place, would be enough (the optional `status_only` run); the
bridge keeps withholding the files. Evidence and summary:
`reference/uspex_pilot/validity_probe/results_23406856/`.

### Scientific evidence archive (before the scientific execution test)

USPEX keeps only the last generation's CalcFolds, so the per-step verdicts and
relaxed structures of earlier generations would be lost with them. After the
validity check and **before** the done file (so before USPEX can read the
result or remove the CalcFold), the launcher commits one record per step to
`<search>/bmd_evidence/steps/<request id>/`
(`backend/structure_search/bridge/evidence_archive.py`): `record.json` (the
request, CalcFold, slot, command, return code, status sent to USPEX, the
verdict exactly as the checker returned it with its reasons and convergence
evidence, the SHA-256 of the exact line appended to the CalcFold's
`bmd_step_validity.jsonl`, the step log's SHA-256), the input `POSCAR` as it
was when the step started and the output `CONTCAR` (withheld or not), each
with its SHA-256; a valid step 5 is marked `final_relaxed_structure`. Writes
go to `.staging/`, are flushed, and become visible by one directory rename;
`index.jsonl` lists each committed record's SHA-256. A record is never
replaced: an identical repeat is a duplicate, a different one is kept under
`conflicts/`. A write a killed launcher left unfinished is moved unchanged
to `interrupted/` on the next start and never completed; a committed record
missing from the index is indexed then, if its hashes match. A failure to
archive is journaled (`evidence_write_failed`) and never changes the status
USPEX receives: the validity decision stays the checker's. If the journal
itself cannot be written, the launcher prints a `BMD-LAUNCHER-CRITICAL:` line
to its stderr (the job's SLURM output) and still publishes the done file. A
record committed by a launcher that died before the done file was never
delivered: the next launcher answers USPEX "lost" (121), and the record stays
as it is. USPEX passes the
bridge no generation, so records carry `generation: null`; the post-run
analysis binds them to generations through USPEX's listing. Text only and
small: never POTCAR, WAVECAR, CHGCAR, OUTCAR or `vasprun.xml`.

### Shared-node searches (12 Nov 2026)

A search's node request is configurable; the default is unchanged (one
exclusive node, `--exclusive --mem=0`, 4 × 48 ranks). `BMD_SEARCH_EXCLUSIVE_NODE=false`
with `BMD_SEARCH_JOB_MEMORY=<amount>` (for example `32G`) asks for a share of
one node: no `--exclusive`, an explicit `--mem`, and `--ntasks` = relaxations
in parallel × ranks per relaxation (`BMD_SEARCH_PARALLEL_RELAXATIONS`,
`BMD_SEARCH_RANKS_PER_RELAXATION`). Planning refuses `--mem=0` on a shared node
and any launch mode but `srun_steps` (`mpirun_pinned` pins fixed cores of a
whole node). The request is part of the plan record, so it is covered by the
plan digest, the resource acknowledgement and the job script. At job start the
job refuses (`launch_setup_failed`, before USPEX) an allocation whose
`SLURM_NTASKS` or explicit memory is not the plan's; the launcher divides the
memory SLURM actually allocated (`SLURM_MEM_PER_NODE`) among the parallel
steps, as before. Ranks per relaxation must be a multiple of KPAR × NCORE = 16
(steps 4–5); the INCAR files do not depend on the rank count.

Resource model of the approved acceptance (3 × 16 ranks, `--ntasks=48
--mem=32G`): the three `srun --exact -n 16 --mem=9830M` steps take all 48
tasks and 3 × 9830 MB of the 32768 MB; nothing is reserved for the USPEX master
and the launcher, which run in the batch step on the job's cores and in its
remaining memory (about 3.3 GB), as on an exclusive node. No core numbers are
set on this path (`srun_steps`: SLURM places each step inside the job's cores;
no `I_MPI_PIN_PROCESSOR_LIST`). This is checked in code and tests only. That
the three steps really start together on disjoint cores of a shared node, and
that the master, the launcher and 16-rank VASP fit their memory under
`ConstrainRAMSpace`, is still to be validated on POWER: the acceptance run's
`parallel`, `pinning` and `memory` checks and SLURM's per-step `MaxRSS` are that
validation. (The same no-reserve pattern, 2 × 4 ranks in an 8-core job, ran on
POWER in validity probe 23406856.)

POWER (checked 12 Nov 2026): `leeburton-pool` shares nodes per core and per
memory (`SelectTypeParameters=CR_CORE_MEMORY`, partition `Exclusive=NO`),
jobs are confined to their cores and memory (`ConstrainCores=yes`,
`ConstrainRAMSpace=yes`), the default is 1 GB per job, and the account and
`owner100d` QOS set no CPU or memory limits. A shared 8-core, `--mem=24G`
job (validity probe 23406856) used at most 74 MB per VASP rank and 578 MB for
the USPEX master and launcher.

### Random seed and per-search node exclusion (27 Nov 2026, for the blind Si8 benchmark)

Two optional planning fields, both without a default. A request that omits
them gives exactly the v1.3.1 plan record, digest, `INPUT.txt` and
`prepared_inputs.json`.

- **`random_seed`** (spec field; USPEX `fixRndSeed`, manual section 4.11:
  "For the same random seed, USPEX should produce the same result. Default:
  0", format example `-2000 : fixRndSeed`). Any non-zero whole number,
  negative values included. The manual states no other limit and the USPEX
  25.0 implementation could not be inspected, so no USPEX range is imposed:
  0 is refused only because it is USPEX's default (omit the field instead;
  a requested seed is non-zero by PI decision), and the signed 64-bit range
  is an input bound, not a USPEX limit. Whether USPEX 25.0 accepts every
  value in that range is not verified. It is written as one
  `<n> : fixRndSeed` line after `stopCrit`. Three things are kept apart:
  the seed **requested** (plan spec and `search.random_seed`), the seed
  **written** (read back from the rendered `INPUT.txt` and recorded in
  `prepared_inputs.json`; preparation refuses a mismatch), and
  **effective RNG determinism**, recorded as *not verified* until a repeat
  run (T1a) shows whether USPEX 25.0 reproduces a search. The execution
  analyser (`reference/uspex_pilot/execution_validation/analyze_execution.py`)
  adds a `random_seed` check for seeded searches only: requested vs
  `INPUT.txt` vs USPEX's copy in `results1/Parameters.txt`. That check is
  `missing` until the form in which USPEX 25.0 writes the seed there has been
  seen on a real run.
- **`excluded_nodes`** (planning request field): a SLURM host list added to
  the deployment's `BMD_SEARCH_EXCLUDED_NODES`. The deployment value is read,
  never changed, and never reduced: the effective `--exclude` is the default
  followed by the new nodes (already-excluded nodes are not repeated). The
  resource request records `exclude` (effective),
  `exclude_deployment_default` and `exclude_additional`, so the exclusion is
  covered by the plan digest, the resource acknowledgement and the job
  script. `structure_search.runtime.launch.excluded_nodes` still records the
  deployment setting. If the deployment default changes, an excluding plan is
  stale and must be planned again (as for any configuration change).

Neither field touches the ladder, INCARs, POTCARs, k-point resolutions,
population sizes, `stopCrit`, operators or candidate-validity policy.

### Job start-up (fixed 13 Nov 2026, after job 23616052)

The first shared-node acceptance job (attempt `fb36402a…`, job 23616052)
stopped one second after its banner with exit status 1, `job_started`
written and nothing else. The job script runs `set -u`; POWER's
`/etc/profile` tests `$HISTCONTROL` without a default (checked read-only on
POWER: under `set -u` it ends the shell), and its output was sent to
/dev/null, so the shell ended silently. (An Lmod `module` function that
expands an unset variable ends it the same way.) The job script now runs
`/etc/profile`, `module purge` and `module load` without `set -u` and restores
it afterwards, with their output in `job_setup.log` in the run directory (or
`/dev/null` if that cannot be written). From the `job_started` guard until
Python starts, an `EXIT` trap records any unexpected stop of the shell as
`setup_failed` / `shell_stopped` with the shell's exit status and the step it
was in, prints a `STOPPED:` line, never replaces an existing status record (it
links the record into place) and keeps the shell's own exit status. In Python,
a failure reading the job request, importing or running the entry point
appends its traceback to `job_setup.log` (it still reaches the SLURM output)
and writes `python_startup_failed` only if no status record exists. Nothing
is retried; the runtime-package check and the frozen plan are unchanged.

### Frozen search plans and local preparation (USPEX integration step 3)

A New structure request is planned as an immutable
`StructureSearchPlan` (`backend/structure_search/search_plan.py`, schema
`bmd_compute.structure_search_plan` v1) whose digest, `sha256:` of the
canonical JSON, covers the whole record:

| Section | Content | Source |
| --- | --- | --- |
| `request`, `composition` | Advanced overrides; the searched composition, reduced to one formula unit and in canonical element order | `prediction_plan.parse_formula` |
| `search` | the resolved spec, the defaults record and whether it applied, cell sizes, energy grade | `spec` |
| `admission` | decision and scope (fixed composition, ambient pressure, the BMD r2SCAN standard) | `admission` |
| `screening_and_ranking`, `incar_files` | the full five-step ladder record, the per-candidate rules (`per_candidate`: start moments, KSPACING, Custodian's corrections) and the exact `INCAR_1..5` texts | `incar_policy` |
| `kpoints` | `KresolStart` per step and its source; on steps 3–5 USPEX's KPOINTS is replaced by the bridge's `KSPACING` | `spec`, `incar_policy` |
| `potcar` | functional, symbols, TITEL, ENMAX, dataset SHA-256, ENMAX-metadata digest, `POTCAR.spec` text; no POTCAR contents | `potcar`, cutoff record |
| `candidate_validity` | per-step criteria, enforcement, POWER verification | `step_validity` |
| `runtime`, `execution` | USPEX program and launch layout; `INPUT.txt` execution settings; launch-bridge script name and SHA-256 | `runtime`, `input_writer` |
| `resources` | the exclusive-node request, marked `provisional_estimate`, `approved: false` | `resources` |

Equivalent formulas give one plan: elements are put in canonical order
(increasing Pauling electronegativity, ties and elements without one by
symbol, the order of pymatgen's `Composition.formula`), so `SiO2` and `O2Si`
have the same plan and digest. As before, a formula is reduced to one formula
unit (`Si8` searches `Si`, `Si2O4` searches `SiO2`); reordering changes
neither counts nor the cell-size range. The formula or spec as entered and
the generating Git commit are kept in the plan's `provenance`, beside the
record and outside the digest; a provenance that does not reduce to the
planned composition is refused. Equivalent override spellings also give one
plan: the spec writes the walltime canonically (`spec.canonical_walltime`,
BMD's `H:MM:SS` parser and `format_walltime`: `048:00:00` and `48:00:00` are
both `48:00:00`, `5:00:00` is `05:00:00`, the duration unchanged; `D-HH:MM:SS`
is not accepted by that parser and is refused), and the plan records each
override as resolved (`08` as 8); the text as entered stays in provenance.

The preview (`/predict`) is a view of this plan and shows its digest. It
and the machine API's read-only `POST /api/v1/structure-search-plans`
(`docs/machine_api.md`) plan through one entry point,
`backend.structure_search.planning.plan_structure_search` (step 4A), so both
give the same plan and digest. `PUT /api/v1/structure-search-attempts/{id}`
(step 4B) prepares an approved plan locally and idempotently in the API
state root, with the bridge path left unbound until remote staging.
`PUT /api/v1/structure-search-attempts/{id}/staging` (step 4C) stages it on
POWER in a fresh `/bmd/bmdguest/searches/<run_name>/`, binds the bridge from
that run's uploaded runtime package, copies and checks the POTCARs, verifies
everything there and records `STAGED` (layout, sequence, interruption
recovery and the meaning of `STAGED` in `docs/machine_api.md`). `STAGED` is
the last verified state; it cannot be submitted yet, and step 4D must
re-verify it on POWER first. The staging-only POWER validation procedure is
`reference/uspex_pilot/staging_validation/README.md`.
`prepare_search_directory(plan, new_dir, bridge_path=...)` writes `INPUT.txt`,
`Specific/INCAR_1..5`, `POTCAR.spec`, `search_plan.json` and
`prepared_inputs.json` into a directory that must not exist yet, after
refusing a wrong digest or a stale plan (today's code would plan the request
differently). `verify_prepared_directory` checks that a directory holds
exactly those files, without symbolic links, and that each equals what the
frozen plan renders. Nothing is submitted; POTCAR files are staged only at
execution.

- The absolute launch-bridge path on POWER is a preparation binding:
  outside the digest, recorded with the preparing commit in
  `prepared_inputs.json`, and checked at execution by
  `verify_execution_binding` (same path, a regular file, the SHA-256 in the
  plan, plan still current). The bridge implementation hash and the runtime
  launch policy are in the digest, so any change makes a plan stale.
- `sleepSeconds` is 30 s, provisionally: its compatibility with real USPEX 25
  has not been independently confirmed.
- Symbolic links anywhere above or inside a prepared directory are refused.
- **Workspace.** The USPEX container sees only `/bmd` (`-B /bmd`), so
  searches run in `/bmd/bmdguest/searches/` (`BMD_SEARCH_WORKSPACE_DIR`),
  separate from the validation area (`/bmd/bmdguest/validation`) and from
  ordinary calculations in `/bmd-db/guest`. The production cache is
  `/bmd/bmdguest/uspex_cache/`; remote search attempt states are kept in
  `/bmd-db/guest/logs/structure_search/submission_attempts/`, which the
  container never needs to see.

### Managed remote staging (USPEX integration step 4C)

Staging (`docs/machine_api.md`, *Structure-search staging*) ends at
`STAGED`: the run directory holds the submission record, the runtime package
uploaded with the attempt, the bound search inputs and the POTCARs copied on
POWER, all verified there. Finalization (runtime-package check, POTCAR
identities, staged-input verification) runs as one command with its own
300 s SSH timeout; other remote commands keep the 60 s default.

**Checked on POWER (7 Nov 2026, attempt `5ead0670`):** one Si search
(plan `sha256:014ef52c…0ebbc`, code `2bbd1ba` + `b13f01f`) was staged as
`bmdguest` in `/bmd/bmdguest/searches/uspex_search-20261107-173622-5ead0670`
and reached `STAGED`; a fresh read-only re-verification passed. The bound
bridge, `INPUT.txt`, the five INCARs, the plan and the manifests passed
independent checks; the staged Si POTCAR was byte-identical to the POWER
library with mode 0600. The attempt recovered from two genuine SSH timeouts
in finalization (then 60 s) without re-uploading any scientific input.
Finalization took 74.9 s (POTCAR identity checks about 37 s, staged-input
verification about 20 s); the recovering request took 104.4 s in all. No
SLURM job, USPEX search or VASP calculation ran, and collecting the evidence
did not change the run. Record and evidence checksums:
`reference/uspex_pilot/staging_validation/RESULTS_20261107_5ead0670.md`.

### Managed submission: job definition and state model (USPEX integration step 4D-1)

Not yet reachable from the API: promotion, submission, monitoring and
cancellation are steps 4D-2 to 4D-4.

- **Job script** (`backend/structure_search/job.py`, schema
  `bmd_compute.structure_search_job_script` v1), rendered deterministically
  from the staged attempt's spec, frozen plan, resource acknowledgement,
  runtime-package manifest and the configured VASP modules: the plan's
  `sbatch_directives` verbatim, then `--job-name=bmds-<attempt[:8]>`,
  `--comment=bmd_attempt:<attempt>` (the reconciliation identity),
  `--chdir=<run dir>` (the working directory SLURM records),
  `--output=<run dir>/slurm-%j.out` and `--no-requeue`. It creates
  `job_started` exclusively first, so a duplicate or requeued job stops
  (status 84) without touching anything; drops every `BMD_*` and jobflow
  variable; loads the modules (recorded as requested and as loaded); and runs
  the job entry point from the uploaded package after the embedded guard has
  verified it (status 85 and no package code if it does not match).
- **Job entry point** (`job.job_main`): re-verifies the staged inputs
  against the frozen plan, including the POTCAR identities (status 80 if
  anything changed); runs the USPEX runtime check (81); then starts the USPEX
  master (`master.build_master_command`, with the plan's bind) and the existing
  launch loop (`launcher.run_search`) with the plan's launch settings and the
  candidate-validity check always on. SIGTERM (cancellation, walltime) stops
  USPEX before its steps. It records each phase in `search_status.json`.
- **Memory per relaxation** (`launcher.allocated_node_memory`, the launcher's
  one policy): node memory less 10 %, divided across the parallel
  relaxations (four 48-rank steps), as before. The node memory is what SLURM
  allocated, never a configured size: `SLURM_MEM_PER_NODE` when it is a
  positive number of MB (or `SLURM_MEM_PER_CPU` × `SLURM_CPUS_ON_NODE`);
  under the plan's exclusive `--mem=0`, where it may be `0` or absent, the
  memory allocated to the running job in its own `scontrol -o show job`
  record (`AllocTRES mem=`; `MinMemoryNode` is a request, `0` under
  `--mem=0`, and is only a cross-check: a positive request that differs makes
  the record ambiguous). A malformed value, or no positive amount, stops the job
  before USPEX starts (status 82, `node_memory_unavailable`). The amount, its
  source and the per-step `--mem` are recorded in `search_status.json`.
- **Three separate answers** (`backend/structure_search/lifecycle.py`):
  SLURM's state, the job's execution outcome, and scientific validity, which
  4D does not assess (`not_assessed`; every step is still held to the
  validity rules). `SEARCH_COMPLETED` needs SLURM `COMPLETED` *and* a
  recorded `uspex_finished` with master status 0; it means the search ended,
  not that a structure is determined (`finalists.status: not_started`).
- **States.** Remote: `STAGING → STAGED → SEARCH_PREPARED → SEARCH_SUBMITTING
  → SEARCH_SUBMITTED`, disjoint from the calculation states, which the
  calculation claim and `sbatch` path refuse. `SEARCH_SUBMITTING` returns to
  `SEARCH_PREPARED` only after a definite `sbatch` refusal, or an operator's
  confirmation that no job exists; an uncertain submission is never repeated
  automatically. Local: `… STAGED → PREPARED → SUBMITTING →
  SUBMITTED | SUBMISSION_UNCERTAIN → SEARCH_COMPLETED | SEARCH_FAILED |
  SEARCH_CANCELLED | SEARCH_TIMED_OUT`.
- **Resource acknowledgement** (schema
  `bmd_compute.structure_search_resource_acknowledgement` v1): the user's
  explicit acknowledgement of the plan's provisional resource request, frozen
  for one attempt and plan with a SHA-256 over the whole record; the job
  script refuses any other.
- **POTCAR identity within one operation** is parsed once per distinct file
  content (`search_plan.ContentAddressedPotcarIdentity`): each check re-reads
  and hashes the file and reuses an identity only for identical bytes, so it
  is as strong as parsing every time. Nothing is kept across operations.

Adding the job module changes the runtime package, so attempts staged before
4D (including the 7 Nov 2026 validation attempt) cannot be submitted.

### Submission-ready promotion (USPEX integration step 4D-2)

`PUT /api/v1/structure-search-attempts/{id}/promotion` (`docs/machine_api.md`)
takes a `STAGED` attempt to `PREPARED` (`SEARCH_PREPARED` on POWER) after the
owner explicitly acknowledges the plan's provisional resource request. It
freezes the acknowledgement, the module snapshot and the job script's
identity, uploads the job script and `resource_acknowledgement.json` without
replacing anything, verifies the whole run directory afresh (including the
job script and the USPEX readiness check on the login node), and only then
records the transition, atomically. It never submits. The frozen plan, ladder,
POTCAR policy and validity rules are untouched. The promotion-only POWER
validation is part C of `reference/uspex_pilot/staging_validation/README.md`.

**Checked on POWER (10 Nov 2026, attempt `14bfbbac`):** a new Si search
(plan `sha256:014ef52c…0ebbc`, code `b7bd184`) was staged and promoted as
`bmdguest` to `SEARCH_PREPARED`. The job script (SHA-256 `a52bee7e…619f`)
and the resource acknowledgement matched the promotion record and the script
parsed; the bridge, scientific inputs and POTCAR identity passed independent
checks; the login-node readiness check passed; no job started and nothing ran.
Record and evidence checksums:
`reference/uspex_pilot/staging_validation/RESULTS_20261110_14bfbbac.md`.

### Exactly-once submission (USPEX integration step 4D-3)

`PUT /api/v1/structure-search-attempts/{id}/submission` (`docs/machine_api.md`)
submits a `PREPARED` attempt to SLURM at most once. Under the attempt's claim
it verifies the run directory afresh (plan, job script, acknowledgement,
runtime package, bridge, POTCAR identities, login-node readiness), records
`SEARCH_SUBMITTING`, then runs `sbatch --parsable` once with no options, so
the frozen `#SBATCH` lines are the acknowledged request. A job ID gives
`SEARCH_SUBMITTED`; a definite refusal returns the attempt to submission-ready;
any other outcome is uncertain and is never resubmitted automatically.
Repeating the request reconciles read-only through `squeue`/`sacct` by the
SLURM comment `bmd_attempt:<id>`, with the job name and working directory as
further checks, and adopts only exactly one job reporting all three, with no
other candidate or contradiction; there is no automatic reset or retry (the
future operator procedure is in `docs/machine_api.md`). The job ID is kept
locally as soon as `sbatch` answers; if POWER's `SEARCH_SUBMITTED` write is
lost, `PUT …/submission/remote-record` completes it after verifying the job
against SLURM, without submitting.

**POWER accounting (read-only checks, Nov 2026):** `sacct` on POWER returns
`JobID`, `JobName`, `State`, `Comment` and `WorkDir` (completed job
`23406856`; its comment was empty, as that probe set none). No `bmdguest` job
since 1 November carries a `bmd_attempt:` comment, so whether an explicitly
supplied `--comment` persists in accounting is unverified. An empty comment
is therefore never taken as evidence either way, and a job whose comment
SLURM does not report is never adopted automatically. The first controlled
POWER submission acceptance test must check, read-only, that the job's
comment is `bmd_attempt:<attempt_id>` in `squeue` while it is queued and in
`sacct -X` after it ends (with `scontrol show config | grep -i
AccountingStoreFlags` recorded), alongside its name and working directory. Scheduler state,
execution outcome and scientific validity are reported separately and none is
read or assessed yet; monitoring, cancellation and finalist refinement are
later steps. The change is service-side only (the runtime package is
unchanged). The plan, ladder, POTCAR policy and validity rules are untouched.

### Monitoring and cancellation (USPEX integration step 4D-4)

`POST …/observations` and `PUT …/cancellation` (`docs/machine_api.md`) are
service-side only; the runtime package is unchanged. An observation reads
SLURM (`squeue`, `sacct`), POWER's clock and the job's own records
(`job_started`, `search_status.json`, launcher heartbeat) read-only, checks
the job against the identity bound at submission (job ID, comment where
reported, exact name and run directory, and a submission time inside the
attempt's submission window, read in UTC with the clock skew measured; times
that cannot be interpreted leave the identity unverified), and appends
write-once evidence. A missing comment is enough to follow an already-bound
job (`partial`), never to adopt an uncertain submission or to cancel. Scheduler state, execution outcome and scientific validity
(`not_assessed`) stay separate. Missing or delayed accounting is `UNKNOWN`;
a terminal state is recorded only from accounting, 120 s after the job's end
by POWER's clock, and never changed afterwards (contradictions go to operator
review). Cancellation records the request, then, after verifying the queued
job's full identity under the attempt's claim, runs `scancel` with the exact
job ID; the outcome is only what a later observation of SLURM shows. A
request refused before any remote cancellation request returns the attempt
to `SUBMITTED`; one stopped later stays `CANCEL_REQUESTED` and is resumed only
by repeating it, with a fresh identity check. There is
no background poller, resubmission or restart; finalists stay `not_started`.

**Checked on POWER (10 Nov 2026, attempt `c6edaf94`, SLURM job 23576570):**
a new Si search with a 15-minute allocation (plan `sha256:4c85cec6…0d42f993`,
job script `71aa6125…6547`, code `364712a`) was submitted once through the
machine API (HTTP 200), its identity verified through `squeue`, observed three
times, cancelled through the machine API after a fresh identity check, and
settled at SLURM `CANCELLED` / `SEARCH_CANCELLED`. The job never started, so
no USPEX or VASP ran: the operational pathway is validated, scientific
execution is not. POWER's accounting does not keep the attempt comment (it is
in `squeue`, not in `sacct`), so a finished job's identity is `partial`, as
designed. Record and evidence checksums:
`reference/uspex_pilot/staging_validation/RESULTS_20261110_c6edaf94.md`.

## 9. Open questions

- Which launch mode, `srun_steps` or `mpirun_pinned`, places 4 × 48 VASP ranks
  correctly on a full node (`I_MPI_DEBUG=4`)? Does Intel MPI respect SLURM's
  per-task core binding?
- After a restart, do individual numbers continue across `results1/` →
  `results2/`? (The output format itself is now known:
  `reference/uspex_pilot/si_bridge/sample_results1/README.md`.)
- Is `value : sleepSeconds` the right `INPUT.txt` form? The manual shows the
  keyword only in prose.
- Who maintains the sandbox `/bmd/shared/uspex25_sandbox`? (Searches use
  their own unpack cache, `/bmd/bmdguest/uspex_cache`, owned by `bmdguest`
  and initialised for the 7 Nov 2026 staging validation.)
- Lab sign-off on the INCAR ladder (#75): final-step smearing, the early-step
  ENCUT (must not fall below any POTCAR's ENMAX in a search), `PREC` of the
  loose steps, how tightly step 4 relaxes every candidate, and `KPAR`.
- BMD review of the resume and cancel exception (#69).
- Who looks after multi-week searches that occupy a whole node?
- The production search workspace is `/bmd/bmdguest/searches` (approved
  7 Nov 2026, used by the staging validation). Its quota, and how old runs
  are retired, are not settled.
