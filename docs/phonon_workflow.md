# Phonon Workflow (Milestone A)

Status: executable and presented. Workflow construction, admission, preview
and a simulated end-to-end run (fake VASP) are tested, and a first live Si run
on POWER (SLURM job 23021014) completed with optical Γ modes at 15.02 THz and
acoustic Γ modes within 0.01 THz of zero. Results presentation is described
under "Results" below (Milestone B).

## Workflow

`phonons` Desired Output (browser and machine API, `--desired-output phonons`):

1. **Stages 1–2 — BMD Standard Geometry Relaxation** (`stage_01`, `stage_02`;
   `bmd_compute.geometry_relaxation/2`, `methodology.md` section 3): two PBEsol
   (`GGA = PS`; PBE until phonon workflow 4, v3.0.0) Geometry Optimisation passes at the BMD standard's common settings
   (`ENCUT = 680` eV, `ENAUG = 1360` eV, `LORBIT = 11`; v1.11.0 used the
   species-dependent cutoff `ceil(1.3 × max ENMAX / 50) × 50` eV), pass 1 `EDIFF = 1e-6`,
   `EDIFFG = -0.01`, pass 2 `EDIFF = 1e-7`, `EDIFFG = -1e-3`, no `ADDGRID`, no
   LargeSigmaHandler. A Custom relax directly before a phonon stage uses the
   pass-2 convergence.
2. **Stage 3 — Phonon Force Calculations** (`stage_03`): atomate2 0.1.5
   `atomate2.vasp.flows.phonons.PhononMaker` on the pass-2 geometry, with `bulk_relax_maker`, `static_energy_maker` and `born_maker` set to
   `None`:
   - `get_supercell_size` — automatic supercell, minimum image length 10 Å,
     `prefer_90_degrees=True` (Si: 2×2×2 conventional cell, 64 atoms,
     1 displacement). 10 Å is an initial practical default (atomate2's own
     default is 20 Å), not a claim of force-constant convergence; check
     supercell convergence per material;
   - `generate_phonon_displacements` — Phonopy, 0.01 Å, `symprec = 1e-5`;
   - `run_phonon_displacements` — replaced at run time by one
     `PhononDisplacementMaker` VASP calculation per displacement;
   - `generate_frequencies_eigenvectors` — Phonopy force constants
     (`FORCE_CONSTANTS`, `phonopy.yaml`), band structure on the seekpath path,
     DOS. No LO–TO correction.

Force calculations use atomate2's `PhononDisplacementMaker` input set
(EDIFF 1e-7, reciprocal density 100, LREAL False, ALGO Normal) at the
common settings (`ENCUT = 680`, `ENAUG = 1360`, `LORBIT = 11`; `methodology.md`,
phonon workflow v3 and v4; v2, in v1.11.0, used the relaxation's species-dependent
cutoff, v1 atomate2's ENCUT 700, and the adaptive geometry convergence's probe
cutoff, removed in v2.0.0, was used before), with BMD amendments: `GGA = PS` (PBEsol, BMD's single semi-local level of
theory, r2SCAN spec section 13, signed 1 Jan 2027; phonon workflow 4, v3.0.0;
workflows 1-3 removed `GGA` and ran PBE), `LMIXTAU` removed, `ISPIN = 1` with `auto_ispin` off, single-point
Gaussian-smeared forces (`ISMEAR = 0`, `SIGMA = 0.2`, `IBRION = -1`, `NSW = 0`,
`ISIF` unset — overriding atomate2 0.1.5's `IBRION = 2`/`ISIF = 3` and the
static set's `ISMEAR = -5`), no Hubbard U (pymatgen's chemistry-based `LDAU*`
and `LMAXMIX` tags removed, as for plain PBEsol relaxations; phonon stages never
select DFT+U), and NCORE never set. No WAVECAR/CHGCAR is carried from the relax.
Displacement calculations run every BMD Custodian handler except
`LargeSigmaHandler`, so `SIGMA = 0.2` is the same in every displacement of the
force set (that handler would lower it separately in each displacement of a
metal).

Phonopy, called by atomate2, is the authority for the supercell, displacements
and force constants. `backend/phonons/plan.py` remains an independent
cross-check of the same displacements (tested), not an execution input.

Settings live in `backend/phonons/workflow.py`; amplitude and symprec are read
from `backend/phonons/policy.py`.

## Scope and admission

- PBEsol only (PBE, refused for new calculations from v3.0.0, stays readable
  in records); the phonon stage must be last and directly follow a full
  (cell + ions) PBEsol Geometry Optimisation.
- Excluded: spin polarisation, SOC, DFT+U, HSE06, Gamma-only. Phonons are
  non-magnetic: BMD's always-on spin (method considerations policy v8) is
  recorded as not applied (`spin_not_applied_phonons_non_magnetic`). A
  `phonons` Desired Output fails closed when the structure contains an
  element of the spin screen, or BMD's automatic treatments would apply SOC
  or DFT+U (`phonons_structure_requires_unsupported_treatment`); Custom
  workflows are refused by the registry and admission
  (`phonon_forces_unsupported_modifier`, `phonons_require_nonmagnetic_pbe`).
- No van der Waals correction: DFT-D3(BJ) is not applied to PBEsol phonons
  (r2SCAN spec section 13; until v3.0.0 the PBE relaxation and forces took
  automatic D3(BJ) on layered and molecular solids, matched on both stages).
- POTCARs: MP24's choices (`potcar_enmax_PBE_64_mp24.json`) on the
  relaxation and the forces alike, one dataset per element as in every other
  BMD calculation (r2SCAN spec sections 2.6 and 3, PR 7; v1.11.0 used
  atomate2's choices). The forces must use the relaxation's datasets
  (`phonon_potcar_mismatch`).
- Refused: a structure whose MP24 POTCARs include a `_h` lanthanide (Dy, Er,
  Ho, Nd, Pm, Pr, Sm, Tb, Tm, Yb: 4f electrons in the valence), in Custom
  workflows too (`phonons_h_lanthanide_unsupported`; signed exception, r2SCAN
  spec section 3, Lee Burton, 27 Dec 2026). A semi-local functional without U with the 4f shell
  in the valence is likely to give metallic 4f bands and unreliable
  frequencies. It refuses an input before any VASP run and judges no result.

## Execution directories

`backend/execution.py` assigns each top-level stage its directory as before. A
nested stage flow gives each of its jobs a named subdirectory, and jobs created
by `Response.replace/detour/addition` get named subdirectories of the job that
created them:

```
stage_01/
stage_02/get_supercell_size/
stage_02/generate_phonon_displacements/
stage_02/run_phonon_displacements/phonon_static_1_of_N/ ...
stage_02/generate_frequencies_eigenvectors/   # phonopy.yaml, FORCE_CONSTANTS, ...
```

All displacements run sequentially inside the one SLURM allocation, each with
the full VASP command.

## Preview

The Build preview and the machine-API plan show, for the phonon stage, the
supercell matrix, atom count and displacement count computed by the same
atomate2/Phonopy job functions from the *submitted* structure, plus the
force-calculation INCAR/KPOINTS/POSCAR of the first displaced supercell. At run
time they are recomputed from the relaxed structure.

## Runtime

phonopy 4.8.1 and seekpath 2.1.0 are parity-critical for phonon submissions
only (`docs/deployment.md`, "Tier 1P"). Install both in the preparation and
POWER environments before preparing a phonon calculation; other workflows do
not depend on them.

## Results

The results view of a phonon workflow shows:

- the relaxation results (final structure, energy, convergence) from the
  stage-1 VASP outputs, because the phonon stage contains Phonopy outputs
  rather than a VASP run;
- the phonon dispersion and the total phonon DOS, read from
  `stage_02/generate_frequencies_eigenvectors/phonon_band_structure.yaml` and
  `phonon_dos.yaml` by the existing results parser
  (`backend/remote_result_parser.py`), which runs on POWER beside the files.

Nothing is recomputed. Frequencies are shown as written by Phonopy, with their
sign (negative values are imaginary modes); there is no interpolation or
smoothing. Phonopy does not write path labels into its band file, so the
high-symmetry labels are recovered by matching segment end points with the
same pymatgen `KPathSeek` path atomate2 used; a path discontinuity is drawn as
a gap with a combined label such as `U|K`. The DOS is Phonopy's total DOS in
states/THz per primitive cell (it integrates to 3N modes; the file is
two-column text despite its `.yaml` name).

The summary lists the Γ frequencies, the minimum and maximum frequencies on
the path, and the negative frequencies. Negative values above -0.1 THz are
described as small (commonly numerical acoustic deviations near Γ); values
below it are reported with the q-points where they occur, as possible
instabilities or convergence problems. The 0.1 THz value is a reporting
threshold, not a stability criterion.

Both plots use the shared results line-plot renderer, including its PNG
download. Missing or unreadable phonon files are listed in the summary and do
not hide the relaxation results.
