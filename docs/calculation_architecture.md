# Calculation Architecture

bmd-compute represents calculations as ordered scientific stages. The user chooses a scientific goal; the backend turns that into a validated stage plan and the corresponding pymatgen/atomate2 inputs.

The v1 executable methodology itself (Desired Outputs, automatic treatments, stage settings, k-points, POTCARs and chaining) is declared in `methodology.md`. This page describes the objects and rules that implement it.

The current architecture is stage-first. Legacy `CalculationSpec` objects remain for compatibility, but new multi-stage behavior should be expressed as `WorkflowSpec`.

## Core Objects

### CalculationSpec

`CalculationSpec` is the compatibility representation for a single scientific purpose:

```python
CalculationSpec(
    purpose=Purpose.STATIC,
    theory=Theory.PBESOL,
    modifiers=frozenset(),
)
```

It should not contain INCAR templates, KPOINTS templates, SLURM resources, or atomate2 maker classes.

### StageSpec

`StageSpec` is the unit of stage-first calculation intent:

```python
StageSpec(
    stage_type=StageType.STATIC,
    theory=Theory.HSE06,
    modifiers=frozenset(),
)
```

Each stage owns its type, theory, modifiers, label, and stage-local options.

### WorkflowSpec

`WorkflowSpec` is an ordered list of stages:

```python
WorkflowSpec(
    stages=[
        StageSpec(StageType.RELAX, Theory.R2SCAN),
        StageSpec(StageType.STATIC, Theory.HSE06),
        StageSpec(StageType.BAND_STRUCTURE, Theory.HSE06),
    ],
)
```

Recommended workflows and custom workflows both serialize to this same object. That keeps workflow construction, generated previews, remote reconstruction, and results handling on one shared path.

## Supported Stage Types

Current stage types are:

- Geometry Optimisation (`relax`)
- Static Energy (`static`)
- Density of States (`dos`)
- Band Structure (`band_structure`)

DOS and Band Structure are terminal analysis stages. Validation requires them to follow a converged Static Energy stage using a compatible theory.

## Theories

Current theory enum values are:

- `pbe`
- `hse06`
- `r2scan`

All three have implemented support. Since v2.0.0 (BMD standard version 3) r2SCAN is the BMD standard: atomate2 0.1.5 `MP24DoubleRelaxStaticMaker` unmodified, whose PBEsol pre-relaxation is recorded as a `pbesol` stage (`docs/r2scan-standard-spec.md`). Since v3.0.0 (r2SCAN spec section 13, signed 1 Jan 2027) PBEsol is the single semi-local level of theory: the declared exceptions (phonons, Custom PBEsol DOS and band structure chains) run in PBEsol, and PBE is refused for new calculations (`retired_theory_for_new_calculations`, `backend/calculations/admission.py`) while its records stay readable. In v2.0.0 the exceptions ran in PBE; until v1.11.0 r2SCAN was future intent only and PBE was the standard.

HSE06 support is stage-specific:

- Geometry Optimisation: supported, with `PRECFOCK = Fast`
- Static Energy: supported, with `PRECFOCK = Accurate` and hybrid-compatible smearing
- Band Structure: supported through atomate2 HSE band primitives when preceded by HSE06 Static Energy
- DOS: supported through atomate2 HSE uniform-mode primitives when preceded by HSE06 Static Energy (the Desired Output) or PBEsol Static Energy (Custom)

## Modifiers

Current modifiers are:

- Spin Polarised
- DFT+U
- SOC
- van der Waals correction (DFT-D3 or DFT-D3(BJ)): records only; not applied to new calculations since v3.0.0 (PBE Relax/Static before)
- Gamma-only
- Ions-only

Modifiers are validated by stage and theory. They are not free-form INCAR fragments.

Important rules:

- SOC is available for new calculations on PBEsol Static Energy stages and uses `vasp_ncl` with Custodian `auto_gamma` disabled.
- HSE06 + SOC remains structurally valid in the registry (so historical HSE06 Static, DOS and Band Structure + SOC records stay readable and executable), but is closed to new calculations by `backend.calculations.admission` (policy `bmd_compute.new_calculation_admission` v1). The admission check runs once, in `main.build_submission_state_from_structure`, after automatic treatments are resolved, so it covers Desired Output, Custom workflow JSON and legacy purpose/theory/modifiers requests on `/build-calculation`, `/prepare-remote` and `/submit`. It never runs when reading records, monitoring or loading results.
- In records before v3.0.0, SOC and van der Waals correction may be combined on PBE Static Energy.
- In BMD-managed Desired Output workflows Spin Polarised is applied automatically to every stage of every structure (SOC stages included, so they start from the pymatgen/Materials Project moments; phonon workflows stay non-magnetic), and, before v3.0.0, DFT-D3(BJ) to PBE Relax/Static stages when zero-dimensional (molecular solid) or two-dimensional (layered) bonded connectivity is detected (see `methodology.md`).
- A failed dimensionality observation is recorded as `not_determined` (with its error, as `dimensionality_not_determined` in the managed plan) and the plan is admitted. Until 1 Jan 2027 it made managed resolution fail closed, because it decided automatic DFT-D3(BJ); the refusal was removed with D3 placement (r2SCAN spec section 13).
- A stage that restarts from the previous fixed charge density (`ICHARG = 11`), or whose generator sizes `NBANDS` from the previous run (PBEsol and HSE06 DOS/Band Structure), must use the same SOC setting as that stage.
- Historical HSE06 DOS + SOC keeps the automatic uniform Gamma mesh; with `ISYM = 0` VASP expands it over the full zone.
- In BMD-managed Desired Output workflows SOC is applied automatically to every non-relaxation semi-local or r2SCAN stage when the heavy-element SOC policy triggers; relaxations remain non-SOC. SOC is omitted from HSE06 stages; the omission is recorded in `automatic_treatments.omitted_treatments` and shown as a red unsupported-combination warning before submission.
- In BMD-managed Desired Output workflows DFT+U follows automatic policy `bmd_compute.dft_u` v1: the pinned pymatgen/Materials Project GGA+U oxide/fluoride rule (O or F is the most electronegative element and a Co, Cr, Fe, Mn, Mo, Ni, V or W is present) with the unchanged MP L/U/J/LDAUTYPE values. It is suppressed only when every charge-balanced pymatgen oxidation-state guess puts every triggering element at d0; with no guess the MP rule applies. Before v3.0.0 it was placed on PBE Relax and PBE Static stages only; no stage of a new calculation receives it (r2SCAN spec section 13, question A4) (Static Energy: the PBE Static; Relaxed Structure: both PBE relaxations; DOS/Band Structure: the PBE relaxation, never the HSE06 stages). It does not change the spin decision and may coexist with SOC and D3 on PBE stages. Parameters are frozen at preparation and verified at run time.
- A stage that restarts from the previous fixed charge density (`ICHARG = 11`) must use the same DFT+U setting as that stage.
- In Custom workflows DFT+U is explicit and is applied only when selected; it is never added or removed automatically.
- Spin polarization is supported where the stage registry allows it.
- Ions-only is a PBEsol relax-stage compatibility modifier (PBE in records).

## Registry And Capability Model

`backend/calculations/registry.py` answers whether a requested `CalculationSpec`, `StageSpec`, or `WorkflowSpec` is supported.

The registry owns:

- supported purpose/theory/modifier combinations
- supported stage/theory/modifier combinations
- stage ordering rules
- compatible precursor requirements
- legacy-to-stage mapping
- user-facing display names and validation messages

The registry should not generate INCAR or KPOINTS settings.

## Theory Policy

`backend/calculations/theory_policy.py` owns centralized theory/stage INCAR amendments.

HSE06 policy is applied by theory plus calculation stage. This avoids workflow-builder special cases and lets mixed workflows such as r2SCAN relax -> HSE06 static -> HSE06 band structure stay stage-local.

Current HSE06 functional policy includes:

```text
LHFCALC = True
AEXX = 0.25
HFSCREEN = 0.2
GGA = PE
```

Stage-specific HSE06 amendments include:

```text
Relax:          ALGO = Damped, TIME = 0.4, PRECFOCK = Fast
Static:         ALGO = Damped, TIME = 0.4, PRECFOCK = Accurate, ISMEAR = 0
DOS:            ALGO = Normal, PRECFOCK = Fast, ISMEAR = -5
Band Structure: ALGO = Normal, PRECFOCK = Fast, ISMEAR = 0, SIGMA = 0.01
```

## Resource Policy

Execution resources are modeled separately from scientific theory in `backend/calculations/resources.py`.

Current allow-lists:

- CPUs: `24, 48, 72, 96, 120, 144, 168, 192`
- Memory GB: `32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 512`
- Queue: `leeburton-pool`

Automatic resources are the default for new calculations
(`backend/calculations/automatic_resources.py`; see
`docs/automatic_resources.md`): 24 CPUs, memory from a measured upper envelope (8-128 GB) and a conservative walltime
estimated per stage from computational descriptors, with identified fallbacks
outside the calibrated domain. Explicit values are kept exactly.

Fixed values and defaults for explicit callers:

```text
nodes = 1
ntasks = 24
memory = 128 GB
walltime = 72:00:00   (explicit callers only; Automatic estimates it)
queue = leeburton-pool
account = power-leeburton-users_v2
qos = owner100d       (for this account only)
```

Walltime is `H:MM:SS` (up to four hour digits), at most `2400:00:00`, the
100-day limit of the `owner100d` QOS. The account and QOS are fixed backend
policy and are not user-editable.

Automatic NCORE is stage-specific. For validated resource selections, eligible Relax, Static, and DOS stages receive the current fixed `NCORE = 4` policy (`DEFAULT_NCORE` in `backend/calculations/resources.py`; eligibility in `backend/calculations/resource_policy.py`). Band Structure stages omit automatic NCORE until parallel band-structure performance is separately benchmarked, and phonon force calculations omit it by design.

The default was `NCORE = 8` until it was reduced to 4 as a reliability correction. A 16-atom Si HSE06 static calculation (VASP 6.4.1, 24 MPI ranks, ENCUT 620 eV, PRECFOCK Accurate) aborted during initialisation with `NCORE = 8` (`SET_INDPW_FULL: insufficient memory`), whereas `NCORE = 4` initialised and ran (25 electronic steps in 2 h, about 6.9 GiB peak RSS) and NCORE unset also ran (20 steps, about 16.2 GiB). This shows the failure depends on the parallel decomposition; it does not show that `NCORE = 8` is unsafe for every system, nor that `NCORE = 4` is optimal for every system. `NCORE = 4` divides every permitted CPU count. Performance tuning should come from benchmarks, not from this single comparison.

## Generated Input Previews

Generated inputs are pre-submission policy previews. They show the INCAR, KPOINTS, POSCAR, POTCAR symbols, and SLURM/script policy bmd-compute intends to use before remote preparation.

Previews are generated for every stage from the submitted structure, without any previous-stage output. At runtime, stage 2 onwards is generated from the stage before it: its relaxed structure, its final magnetic moments (spin-polarised stages without SOC), k-points and band paths regenerated for the relaxed cell, `NBANDS` derived from it, the HSE06 DOS `SIGMA` that follows its band gap, and, for PBEsol DOS/Band Structure, its charge density. These are expected differences, not methodology deviations; see `methodology.md` section 7.

Preview generation and remote execution should share the same stage builders for policy-sensitive inputs. New modifiers and theory amendments should include tests comparing preview and reconstructed execution paths.

## Stage Directories

Multi-stage workflows preserve every stage output in separate directories.

Examples:

```text
stage_01/
stage_02/
stage_03/
```

The legacy Double Geometry Optimisation workflow keeps its historical names:

```text
relax_01/
relax_02/
```

These names are internal execution/result details. The UI presents the scientific calculation plan rather than implementation-level job names.

## Submission And Execution

Submission state includes the serialized `WorkflowSpec`, resources, environment, cluster policy, remote paths, and provenance.

Remote execution reconstructs the workflow from `submission.json`, configures atomate2/Custodian, and runs the stages in order. The sbatch allocation controls `SLURM_NTASKS`; the VASP command resolver expands the runtime task count before Custodian receives argv.

A workflow runs in one SLURM allocation. The runner first checks that the POWER scientific stack matches the versions recorded at preparation and stops before any VASP work if it does not (`runtime_environment.json`). An unsuccessful (unconverged) stage fails the workflow and no dependent stage runs. Reaching the walltime (`TIMEOUT`) or any other failure ends the run as failed. Results are read for a job in any state SLURM ended it in (for example `COMPLETED`, `FAILED`, `CANCELLED` or `TIMEOUT`), stage by stage. A stage is finished when its `vasprun.xml` parses completely. A finished stage VASP converged (pymatgen's `converged_electronic`, and `converged_ionic` for relaxations) returns its values; one VASP did not converge returns no values, only "VASP did not converge this stage (electronic: NELM reached / ionic: NSW reached); no result is provided", naming the part that failed. Without a readable verdict the values are returned marked "Convergence not assessed (BMD defect): <reason>". The page states the state the job ended in (Lee Burton, 28 Dec 2026; up to v1.11.0 results were loaded only for a completed run, from its final stage). Running again is a new submission attempt in a new run directory, and completed stages are not reused; continuing a workflow across allocations is not part of v1.

Submission idempotency is enforced by server-side state in the remote logs area. Repeated submit attempts with the same attempt id should not create duplicate SLURM jobs once a submission has reached the protected state.

## Results

Generic results include final structure and total energy information where available.

Workflow-specific scientific visualizations are plugged into a generic result-rendering path:

- Density of States: pymatgen-parsed DOS Plotly visualization
- Band Structure: pymatgen-parsed band structure Plotly visualization with high-symmetry labels, spin-aware legends, Fermi-level alignment, and default `[-10, 10]` eV viewport

Result parsing runs remotely where possible and returns JSON-safe compact payloads to the web process.

## Current And Future Boundary

Supported now:

- the browser Desired Outputs: Relaxed Energy, Relaxed structure, Electronic density of states, Electronic band structure and Phonons, plus the legacy Energy only identifier kept for the machine API, bmd-run and historical records (see `methodology.md`)
- the r2SCAN standard (PBEsol pre-relaxation -> r2SCAN relaxation -> r2SCAN static), on MP24's POTCARs
- Custom PBEsol relax/static/relax-static/double-relax/DOS/band-structure workflows (PBE until v3.0.0)
- HSE06 relax/static/relax-static stages and workflows
- HSE06 DOS after PBEsol or HSE06 Static Energy, and HSE06 band structure after HSE06 Static Energy; the Desired Outputs run them on the r2SCAN geometry with MP24's POTCARs
- Spin Polarised and SOC, applied automatically in Desired Output workflows and by selection in Custom workflows (DFT-D3/DFT-D3(BJ) and DFT+U in records before v3.0.0)

Not part of v1 (deliberately unsupported, or post-v1 candidates rather than commitments):

- SOC relaxation and semi-local DOS/Band Structure + SOC
- HSE06 + SOC for new calculations (historical records remain readable)
- Dielectric/optics
- GW
- arbitrary user INCAR or KPOINTS editing (rejected at validation)
- continuing a workflow across SLURM allocations, or reusing completed stages
- non-linear jobflow directory semantics beyond the current linear stage chains

## Executable Capability JSON

bmd-compute exposes its executable stage capability description through a small read-only JSON producer:

```bash
python -m backend.calculations.capabilities
```

The command serializes the existing stage introspection layer (`list_stage_definitions()` and `describe_stage()`) and does not create a second capability registry. The payload is versioned with `schema_version = 1`, includes producer provenance when Git information is available, and is intended for internal BMD ecosystem consumers such as bmd-check. Its additive `stage_modifier_support` field enumerates the complete modifier sets accepted by stage validation for each supported stage/theory pair; it is derived from the registry rather than maintained as a second support table. These are stage-local combinations, so workflow chaining, material-dependent settings and option validation still apply separately.

The payload describes bmd-compute's executable calculation methodology: the stages, theories, settings and treatments this checkout implements and can execute. bmd-compute is the authority for that executable methodology. bmd-store supplies curated supporting evidence, validation records, datasets and tools; it does not define bmd-compute methodology. The payload does not claim that any capability has been scientifically validated or adopted; that remains human judgment, recorded separately.

Consumers establish compatibility from the machine-readable fields `schema_version` and `source.repository` (`"bmd_compute"`). The `scope` strings are human-readable descriptions and may be reworded without a schema change; consumers must not compare them for equality. Schema-v1 consumers must ignore unknown additive object fields, which keeps the new modifier-support description compatible with existing consumers.

The stage-level sections (`base_stage_definitions`, `capabilities`, `stage_modifier_support`) describe stage definitions and implemented internal stage combinations. `stage_modifier_support` is not an availability list: it includes combinations kept only so historical records stay readable, each entry is marked `describes: implemented_internal_stage`, and its `legacy_record_only_modifier_combinations` names those refused for new calculations. Six additive sections describe the layers above them, so a consumer does not mistake stage defaults or registry acceptance for what a new calculation runs:

- `release_identity`: the exact release tag of the checkout (`git describe --tags --exact-match`, or `null`), its commit and dirty state, and `released_code` (an exact tag on a clean checkout). `deployment_verified` is always `false`: the record describes source code, never a running service.
- `desired_outputs`: every Desired Output identifier from the registry, with its menu description, requested stage sequence and protocol passes, whether the browser hides it (`energy_only`) and the Custom entry. Automatic treatments and frozen POTCAR records are resolved per structure afterwards.
- `new_calculation_admission`: the admission policy as data. `modifier_availability` partitions each stage/theory pair's implemented combinations into `available_for_new_calculations` and `legacy_record_only`; `closed_combinations` marks each refused pair (HSE06 + SOC) `legacy_record_only` with `available_for_new_calculations: false` and its diagnostic code; and `phonon_workflow_restrictions` states the workflow-level phonon limits.
- `protocols`: the two-pass geometry relaxation protocol, the BMD standard's common settings (`protocols.bmd_standard.common_vasp_settings`: ENCUT 680 eV, ENAUG 1360 eV and LORBIT 11 on every stage, managed or Custom; until v1.11.0 a species-dependent plane-wave cutoff rule), and `stage_definition_defaults`, which names the relax settings these replace and shows the replaced values read from the relax stage definition. Those stage defaults are used only to rebuild workflows recorded before the protocol.
- `experimental_capabilities`: structure search (USPEX), with status `experimental`, methodology status `provisional`, validation status `not_validated`, its admission scope and the name of the service setting that gates execution. The record never reports that setting's state in a running service.
- `validation`: status `not_asserted`, an empty `claims` list and the permitted (negative) statuses. Implemented does not mean validated.

Validation wording is guarded structurally in `tests/test_capabilities_contract.py`, not by banned words: validation-status keys may carry only `not_validated` or `not_asserted`, no key may assert a claim, and the words validated, approved and adopted must be negated within their clause. Accurate negative statements and registry names such as "BMD Standard Geometry Relaxation" are therefore allowed.

**Technical debt: restated structure-search description.** The producer must not import runtime machinery, and the structure-search modules and machine API router import `backend.config`. The structure-search defaults policy, admission scope (including the provisional limits), machine API routes and execution-gate setting are therefore restated in `backend/calculations/capabilities.py`, and `tests/test_capability_descriptions.py` checks each one for equality with `backend.structure_search` and `compute_api.router`. They are the only restated scientific constants in the producer and no others may be added. The debt is removed by moving these definitions into an import-light module that the runtime and the producer both read; that changes the runtime package and should ship with a release that already plans a new runtime package digest.

`tests/test_capability_descriptions.py` checks every section against the planner (`main.plan_calculation_request`), the admission policy and the registry.

Provenance inspection runs `git` with `--no-optional-locks` (and `GIT_OPTIONAL_LOCKS=0`), so invoking the producer never refreshes or rewrites the checkout's Git index.
