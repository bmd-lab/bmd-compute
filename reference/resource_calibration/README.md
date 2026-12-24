# Automatic resource calibration (policy 3)

This folder holds the data behind `bmd_compute.automatic_resources` version 3
(`backend/calculations/automatic_resources.py`, `docs/automatic_resources.md`).

- `measurements.csv` is the data table: one row per VASP stage.
- `fit_envelope.py` refits the memory envelope from it and checks the walltime
  per-SCF-step envelope against it. It uses the standard library only:
  `python fit_envelope.py`.

`tests/test_automatic_resource_calibration.py` checks that the policy's
constants cover every row.

No new calculations were run for this calibration.

## Sources

| Source | Jobs | What was read |
|---|---|---|
| `telemetry_2026-10-16` | 44 BMD Compute jobs (24 ranks, VASP launched with `mpirun`) | The 16 October 2026 telemetry snapshot (`bmd_telemetry_phase1`, `data_20261016`), built with that study's `04_build_dataset.py`. Raw inputs (SHA-256): `runs_guest.jsonl` 7e0d767f…842fec and `sacct_bmdguest.psv` 9488d8ae…b4ed9e. |
| `au_v5_2026-12` | 24176016 (array tasks 2, 3) and 24415707 (task 0) | `sacct` (MaxRSS, AveRSS, Elapsed) for these job IDs only, and the OUTCARs under the Au V5 statics folder on POWER, read-only on 24 Dec 2026 |

Only BMD Compute's own jobs are included:

- The telemetry rows are the service's runs. Other work under the same
  account was left out.
- Runs of Sn–S compositions were excluded.
- Chemistries other than the reference systems already named in the docs (Si,
  MgO, NiO, Au and Bi2Se3) are labelled by class only: "magnetic metal",
  "magnetic oxide" or "semiconductor". The SLURM job ID identifies each row.

## Measured quantities

- **Job peak memory (GB, GiB-based).**
  - For telemetry jobs it is the MaxRSS of the SLURM step that runs `mpirun`.
    POWER uses `jobacct_gather/cgroup`, so that one step contains all 24 ranks
    and its MaxRSS is the job's VASP memory.
  - For the V5 statics, which were launched with `srun -n 24`, SLURM reports
    MaxRSS per rank. The table uses 24 × the largest rank's MaxRSS as an upper
    bound; the per-rank mean is listed beside it.
  - Both are sampled every 30 s, so a short spike can be missed. The 1.5x
    margin covers that.
- **Per-SCF-step time** is the OUTCAR's mean LOOP real time (telemetry) or
  LOOP+ real time ÷ SCF steps (V5).
- **Descriptors** are the OUTCAR's NKPTS, NBANDS and FFT grid, plus the atom
  count. The estimator reproduces them at plan time (see
  `docs/automatic_resources.md`); its band count is at or above VASP's.

## Memory model

```text
M = 1 GB (runner) + 0.1 GB x ranks + (a X + b P) x max(1, ranks / 24)
X = k-points x bands x FFT points x (2 for ISPIN=2 or SOC)    (wavefunctions)
P = k-points x atoms x FFT points                             (projectors, LREAL = False)
```

Fit method:

1. The per-rank term is fixed at 0.1 GB, because the smallest jobs used 1.6–1.9 GB on 24 ranks.
2. For each a on a grid, take the smallest b at which the envelope covers every PBE job.
   A multi-stage job is covered when its largest stage prediction is at or above the job's peak.
3. Keep the (a, b) with the smallest mean over-prediction.
4. Round both coefficients up to two significant figures.

The fit gives a = 2.8e-9 and b = 6.5e-9 GB on 32 PBE jobs. Without the runner
gigabyte, the envelope is 1.00–2.17 times the measured peak (median 1.29). The
runner allowance is for the batch step beside VASP (Python, Custodian and
Jobflow), which reached 0.8 GB.

The request is 1.5 × M inside the measured range and 3 × M outside it, rounded
up to the next step. That makes it at least 1.5 times every measured peak.
Typical ratios are 1.7–2.5; small jobs sit higher because of the 8 GB floor.

The measured range, in the estimator's own descriptors:

- X up to 6.2e9: the Au fcc SOC static, 9261 k-points and 24 bands.
- P up to 3.4e8: the 64-atom Si phonon supercell.
- At most 64 atoms and 315 bands.

## Walltime check

The policy 2 per-SCF-step envelope, `1.61e-6 x D^0.75` s, was not refitted.

- On the completed PBE stages here, the measured step time is at most 0.99 of
  the envelope.
- On the Au V5 SOC statics it is 0.66–0.93 of the envelope, at D up to 8.4e10,
  beyond the telemetry's 5.5e10.

Those statics are why the calibrated walltime range now reaches 9261 k-points and D 8.5e10.

## Limitations

- All rows use 24 ranks. Memory scaling with more ranks is assumed linear in
  ranks / 24, which is conservative compared with the one hybrid observation
  (Bi2Se3 HSE06+SOC used 1.49 times the memory on 48 ranks).
- The telemetry ran with NCORE = 8 and the V5 statics with NCORE = 4, which is
  today's default. NCORE = 4 was chosen as the lowest-memory working setting,
  so the telemetry should not under-state today's memory.
- There is no hybrid (HSE06) memory model. Hybrid memory grows faster than X
  (Si2 HSE06 band structure: 6.8 GB at X = 1.2e8), so hybrid stages keep the 128 GB fallback.
- There is no ionic-step model. Relaxations are sized for their NSW bound,
  which is the main reason for the remaining walltime over-estimate.
- The magnetic and transition-metal systems are few (3 magnetic-metal jobs,
  1 magnetic-oxide job, 2 NiO jobs).

## Smallest measurement set proposed (not run; needs Lee's approval)

Four PBE jobs at today's standard settings (spin on, Δk 0.020 statics) would
move the commonest extrapolated cases into the measured range:

1. Si40 `energy_only`, 24 ranks: P 8.7e8 and D 8.9e10.
2. Si64 static on the static k-point standard: P 4.7e8.
3. α-Fe2O3 (DFT+U, antiferromagnetic) static on the full 504-k-point mesh: P 5.6e8 and D 1.0e11.
4. Bi2Se3 PBE+SOC static on its 392 k-point full mesh: X 4.4e10. This is the
   largest predicted PBE memory, and the only one above 128 GB.

Estimated cost, at the per-step envelope with 20–30 SCF steps plus initialisation on 24 ranks:

| Job | Core-hours, at most |
|---|---|
| Si40 | about 70 |
| Si64 | about 50 |
| Fe2O3 | about 100 |
| Bi2Se3 SOC | about 480 |

Measured steps have run at 0.1–0.9 of the envelope, so the real cost should be well below these figures. Without job 4 the set is at most about 220 core-hours.

Each job would run with a generous manual memory request and `sacct`
recording, then be added to `measurements.csv`.
