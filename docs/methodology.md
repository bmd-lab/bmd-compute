# bmd-compute v1 Executable Methodology

This page declares the executable calculation methodology bmd-compute v1
implements and runs. bmd-compute is the authority for this executable
methodology. Scientific validation and adoption of any choice remain human
judgment and are not claimed here.

Values below are what the pinned scientific stack
(`constraints/scientific-runtime.txt`) generates through bmd-compute's stage
builders today. Some are set by bmd-compute itself; others come from the pinned
atomate2/pymatgen input sets and are adopted here deliberately, so that a
future dependency change has to reproduce them on purpose rather than by
accident. `tests/test_declared_methodology.py` checks the scientifically
meaningful values against generated inputs.

**The BMD standard** (`backend/calculations/bmd_standard.py`). One version,
`BMD_STANDARD_VERSION` (currently 3), identifies the numbers and rules on this
page, and every calculation plan records it (plan digest and plan response
`policies`, submission provenance) together with
the sub-rule ids it is made of (`common_vasp_settings/1`, `static_kpoints/1`,
`static_smearing/2`, method considerations, DFT+U, geometry relaxation,
Custodian, phase-diagram static; v1.11.0 also listed `plane_wave_cutoff/1`,
`static_energy_cutoff/1` and the geometry convergence). The
structure-search INCAR ladder, search admission and finalist selection, and
the phonon workflow keep their own versions. The standard also declares the
values BMD inherits from atomate2/pymatgen without writing them (`NELM = 200`,
phonon-force `EDIFF = 1e-7`, relaxation reciprocal density 64, PBEsol DOS
reciprocal density 100); `tests/test_bmd_standard.py` pins the generated
INCAR and KPOINTS of representative systems, so an upstream change fails the
tests instead of changing calculations.

**Common settings on every stage** (`bmd_compute.common_vasp_settings/1`,
Lee Burton, 28 Dec 2026: "i want the vasp settings to be consistent across
all bmd functions"). Every stage BMD writes runs at `ENCUT = 680` eV,
`ENAUG = 1360` eV and `LORBIT = 11`, MP24's values: the r2SCAN standard's jobs
from MP24's own sets, and every PBEsol, HSE06 and phonon force stage
from `vasp_stage_definitions.apply_common_incar_settings`. The only stages
without them are the structure search's screening steps 1-2 (the USPEX
manual's INCARs, section 10). Any other difference between BMD functions is
a signed exception:

| Setting | MP24 (r2SCAN standard) | Differs on | Signed basis |
| --- | --- | --- | --- |
| `ENCUT`, `PREC`, `EDIFF`, `EDIFFG` | 680 eV, Accurate, 1e-5, -0.02 | search steps 1-2: ENMAX-based "early" cutoff, `PREC` Low/Normal, `EDIFF` 1e-2/1e-3 | search ladder (lab decision 6 Nov 2026; Q-D1, 27 Dec 2026) |
| `EDIFF`, `EDIFFG`, `ALGO`, smearing, k-points, `ISPIN` | 1e-5, -0.02, Normal, Gaussian 0.05 / tetrahedron, `KSPACING` by gap, 2 | phonons: 1e-6/1e-7, -0.01/-0.001, Fast, Gaussian 0.2, reciprocal density 64/100, non-magnetic | phonon exception (r2SCAN spec section 3, 27 Dec 2026; PBEsol from section 13, 1 Jan 2027) |
| `EDIFF`, `ALGO`, smearing, k-points, `ADDGRID` | as above | HSE06 static, DOS, band structure: 1e-6, Damped/Normal, Gaussian 0.05 / tetrahedron / 0.01, reciprocal density 64/100 and the band path, `ADDGRID` | "HSE06 unchanged" (r2SCAN spec section 3) |
| `EDIFF`, `EDIFFG`, `ALGO`, smearing, k-points, `ADDGRID` | as above | Custom PBEsol relaxation, static, DOS, band structure: the semi-local values of this page | "PBE DOS / Band Structure (Custom) unchanged", decision D1 (r2SCAN spec section 3), in PBEsol from section 13 (1 Jan 2027) |

Until v3.0.0 (r2SCAN spec section 13, signed 1 Jan 2027) these exceptions ran in
PBE, and Custom PBE DOS and band structure chains used atomate2's POTCAR
choices; from v3.0.0 every stage uses MP24's choices (section 5) and PBE is
refused for new calculations, its records still readable.

Settings that only choose which files VASP writes (`LWAVE`, `LCHARG`,
`LAECHG`, `LVTOT`, `LELF`) differ by stage; MP24 itself sets them differently
for its relaxation and its static.

**Version 3: the r2SCAN standard** (`backend/calculations/r2scan_standard.py`,
`docs/r2scan-standard-spec.md` section 2.3, signed by Lee Burton,
27 Dec 2026). The standard calculation is atomate2's
`MP24DoubleRelaxStaticMaker` run unmodified: a PBEsol pre-relaxation
(`MP24PreRelaxMaker`), an r2SCAN relaxation (`MP24RelaxMaker`) and an r2SCAN
static (`MP24StaticMaker`) on pymatgen's `MP24RelaxSet`/`MP24StaticSet`
(`ENCUT = 680` eV, `EDIFFG = -0.02` eV/Å, Gaussian `SIGMA = 0.05` eV in the
relaxations, tetrahedron in the static, `KSPACING` from the previous job's
band gap and 0.22 Å⁻¹ without one). BMD sets only the job name, Custodian's
handlers (section 8), `NCORE`, `ISPIN` (the spin rule) and the SOC tags (the
SOC rule). It applies no DFT+U and no dispersion correction (section 2).
Declared exceptions, each on the semi-local settings this page describes, in
PBEsol (BMD's single semi-local level of theory since r2SCAN spec section 13,
signed 1 Jan 2027; they ran in PBE until v3.0.0, and v2.0.0 (tag 73614995) reproduces
those PBE exceptions):
the Phonons workflow (relaxation and forces, on the MP24 POTCARs; phonons
of compounds with a `_h` lanthanide POTCAR are refused, section 3); the
HSE06 density of states and band structure, whose HSE06 stages run on the
r2SCAN standard's geometry with its POTCARs (spec PR 7; v1.11.0 ran them
on a PBE BMD Standard Geometry Relaxation); Custom PBEsol density of states
and band structure with their PBEsol precursors (decision D1); and the
structure-search screening ladder (section 10). The
phase-diagram static was one until spec PR 5, which made it the r2SCAN
standard's static (`phase_diagram_static/2`). Version 2's PBE
standard is reproduced by v1.11.0; every record keeps the version it ran
under.

Related pages: `calculation_architecture.md` (objects and validation rules),
`atomate2_capabilities.md` (upstream mapping), `input_reference_contract.md`,
`provenance.md` and `run_records.md`.

## 1. Workflows

### Desired Outputs

| UI choice | Key | Stages |
| --- | --- | --- |
| Relaxed Energy | `relaxed_energy` | PBEsol pre-relaxation -> r2SCAN relaxation -> r2SCAN Static Energy (the r2SCAN standard) |
| Relaxed structure | `relaxed_structure` | PBEsol pre-relaxation -> r2SCAN relaxation |
| Electronic density of states | `electronic_dos` | PBEsol pre-relaxation -> r2SCAN relaxation -> HSE06 Static Energy -> HSE06 Density of States |
| Electronic band structure | `electronic_band_structure` | PBEsol pre-relaxation -> r2SCAN relaxation -> HSE06 Static Energy -> HSE06 Band Structure |
| Phonons | `phonons` | BMD Standard Geometry Relaxation (PBEsol) -> PBEsol Phonon Force Calculations (`phonon_workflow.md`; PBE until v3.0.0) |
| Energy only (legacy; not in the browser menu) | `energy_only` | r2SCAN Static Energy |
| Phase-diagram static (Phase diagram only; not in the menu) | `phase_diagram_static` | r2SCAN Static Energy, Spin Polarised, no dispersion correction, no +U |

The PBEsol pre-relaxation, r2SCAN relaxation and r2SCAN Static Energy are the
three jobs of the r2SCAN standard (BMD standard version 3, above; section 3).
The BMD Standard Geometry Relaxation (`bmd_compute.geometry_relaxation/2`,
section 3) is two PBEsol Geometry Optimisation stages (pass 1, pass 2; PBE
until v3.0.0); it serves only the declared exceptions (Phonons, and Custom PBEsol chains;
the HSE06 workflows used it until spec PR 7, v1.11.0 included). The Custom menu's "BMD Standard Geometry Relaxation"
recipe is the r2SCAN standard's pre-relaxation and relaxation.

Desired Outputs are resolved on the server from the structure: the automatic
treatments in section 2 are added to the stages above and the result is frozen
at preparation.

The energy-producing choices differ as follows:

- **Relaxed structure** runs the PBEsol pre-relaxation and the r2SCAN
  relaxation of the r2SCAN standard and reports the r2SCAN relaxation's
  structure and energy. It has no separate single-point stage.
- **Relaxed Energy** runs the same two relaxations and then the r2SCAN Static
  Energy (`MP24StaticMaker`: `NSW = 0`, tetrahedron `ISMEAR = -5`) on the
  structure the r2SCAN relaxation produced: atomate2's
  `MP24DoubleRelaxStaticMaker`. The reported total energy is the static's;
  the reported structure is the r2SCAN relaxation's (the static does not move
  atoms). All three stages run in one allocation (section 8). Automatic
  treatments follow section 2 per stage: spin on every stage, SOC on the
  final static only (so for heavy-element structures the geometry is relaxed
  without SOC and the energy is evaluated with it), and no DFT+U or
  dispersion correction on any stage.
- **Energy only** (`energy_only`) is a fixed-geometry single point on the
  submitted structure: from BMD standard version 3 the r2SCAN Static Energy
  alone, which has no previous job and so runs at `KSPACING = 0.22` Å⁻¹
  (records of version 2 and earlier ran the PBE Static Energy of section 3).
  It keeps this meaning for the machine
  API, BMD Run and historical records, but is no longer offered in the
  browser's Desired Output menu; a browser request that names it (a legacy
  form post or a historical record) still builds it and shows it as
  "Energy only (legacy)". A fixed-geometry static remains available to
  students as a one-stage Custom workflow.
- **Phase-diagram static** (`phase_diagram_static`, policy
  `bmd_compute.phase_diagram_static/2`) is planned only by the Phase diagram
  feature (`phase_diagram.md`) and for structure-search finalists. It is the
  r2SCAN standard's static (`MP24StaticMaker`, version 3 above; the same
  calculation as Energy only) on an already relaxed geometry, resolved with
  the automatic treatments of section 2, checked after that resolution
  (`backend/calculations/phase_diagram_recipe.py`): the stage must be Spin
  Polarised, which the always-on spin rule of section 2 already makes it
  (starting moments as in section 6), it never carries +U, and it never
  carries a dispersion setting (no stage of a new plan receives DFT-D3; a
  trigger that fired is recorded as removed, and a plan that still carried
  one would be refused). Level of theory: spin-polarised r2SCAN single points
  on BMD r2SCAN-relaxed or MP-relaxed geometries (r2SCAN spec section 5,
  accepted 26 Dec 2026). Policy 1 (until spec PR 5) was the PBE Static Energy
  of section 3 with the static k-point rule and BMD's +U, on BMD-relaxed
  (possibly PBE-D3) or MP-relaxed geometries (Lee Burton, 18 Dec 2026).
- **Custom** runs exactly the stages and Advanced Options the user chooses
  (below).

### Custom workflows

A Custom workflow is an ordered list of stages the user chooses. Each stage's
type, theory and Advanced Options (Spin Polarised, DFT+U, SOC, van der Waals
correction) must be a combination the stage registry supports, and chaining
rules (section 7) apply. Custom workflows are never changed automatically; the
automatic rules below are only offered as advice.

A workflow is managed or Custom by its selection, never by its stages: the
browser's Desired Output selector (carried unchanged by the Prepare, Submit
and Monitor forms) and the machine API's `desired_output`/`custom` choice are
authoritative. A Custom workflow whose stages match a Desired Output (a single
static, relax -> relax, relax -> relax -> static, the DOS, band-structure or
phonon sequences) stays Custom through Build, Update Calculation, Prepare,
Submit and execution, and receives no automatic treatments. Its executable
specification carries no client-supplied descriptive metadata: a posted
workflow `recipe`, workflow `label` or stage `label` is dropped (set to null)
before planning, so no managed Desired Output identifier can be recorded on a
Custom workflow or in its provenance.

Monitoring and Resume show the workflow recorded in BMD Compute's job record:
a managed Desired Output is identified by its recorded automatic-treatment
resolution (which must agree with the workflow's recipe), and a workflow with
neither is Custom. Posted workflow fields are not used, identity is never
inferred from the stage sequence, and a workflow the record cannot identify
is not shown. Stage options may carry only
supported treatment settings; free-form INCAR or KPOINTS values are rejected.

### Structure constraints

No workflow, Desired Output or Custom, runs with user-supplied atomic
constraints. A structure carrying VASP selective-dynamics flags (a POSCAR
`Selective dynamics` block with at least one `F`, or a `selective_dynamics` site
property) is rejected with diagnostic code `selective_dynamics_unsupported`
before any VASP input is generated; the flags are never stripped or passed on.
An all-`T` block constrains nothing and is discarded by pymatgen when the POSCAR
is parsed, so it is accepted as an ordinary structure.

## 2. Automatic treatments (Desired Outputs only)

| Treatment | Trigger | Stages that receive it | Settings |
| --- | --- | --- | --- |
| Spin polarisation | always (every structure; method considerations policy v8, unchanged in v9) | every stage, HSE06 and SOC stages included; not phonon workflows (see below) | `ISPIN = 2` with the starting moments of section 6 |
| van der Waals correction | pymatgen CrystalNN bonding plus Larsen dimensionality finds zero-dimensional (molecular solid) or two-dimensional (layered) bonded connectivity; one-dimensional (chain) and three-dimensional connectivity do not trigger it | no stage of a new calculation (r2SCAN spec section 13: PBE Geometry Optimisation, Static Energy and phonon forces until v3.0.0); never the r2SCAN standard (a stated limitation, below) | DFT-D3(BJ), `IVDW = 12` (records only) |
| Spin-orbit coupling | the structure contains a 4d (Y-Cd) or 5d (Hf-Hg) transition metal, a lanthanide (La-Lu), an actinide (Ac-Lr), or Tl, Pb, Bi, Po | every semi-local stage except Geometry Optimisation, and the r2SCAN Static Energy; never a relaxation and never HSE06 (omitted with a red warning, see below) | non-collinear, see below |
| DFT+U | advisory only on a plan with a Custom PBEsol Geometry Optimisation or Static Energy (method considerations policy 10; policy 9: PBE); policy `bmd_compute.dft_u` v1: O or F is the most electronegative element and Co, Cr, Fe, Mn, Mo, Ni, V or W is present, unless every charge-balanced pymatgen oxidation-state guess puts every such element at d0 | no stage of a new calculation (PBE Geometry Optimisation and Static Energy until v3.0.0); never HSE06 | pinned Materials Project/pymatgen GGA+U values unchanged (Dudarev, `LDAUTYPE = 2`, U on d states, J = 0), frozen at preparation and verified at run time. The Materials Project fitted these values with its own PAW datasets (`Fe_pv`, `Mn_pv`, `Ni_pv`, `Cr_pv`, `Mo_pv`, `V_pv`, `W_pv`, `Co`), not with the datasets of section 5; the Methods output says so |

**The r2SCAN standard: no DFT+U, no dispersion** (method considerations
policy 10, `docs/r2scan-standard-spec.md` sections 4.1, 4.2 and 13.3). The DFT+U
consideration is raised only for a plan that has a Custom PBEsol Geometry
Optimisation or Static Energy stage (policy 9: PBE), never the standard's
PBEsol pre-relaxation, so the r2SCAN standard (Relaxed Energy, Relaxed
structure, Energy only) never receives U: the Materials Project U values were
fitted for GGA with its own PAW datasets and do not transfer to r2SCAN.
Since spec PR 7 no Desired Output has a PBE Geometry Optimisation or
Static Energy that can receive +U: the HSE06 workflows relax with the
r2SCAN standard, and phonons refuse structures that would get U. The
HSE06 workflows' PBE relaxations received +U until then (v1.11.0
included), and the phase-diagram static until spec PR 5. A Custom PBEsol
relaxation or static shows the DFT+U advisory: semi-local PBEsol gets
transition-metal oxides such as NiO qualitatively wrong just as PBE does.
The advisory is a warning only: from v3.0.0 no new calculation takes +U,
automatic or Custom (section 13, A4), and the automatic placement code was
removed; the rule still runs, is recorded with each plan and refuses phonons
for structures it triggers.
The dispersion considerations are raised on every plan; on a plan with no PBE
stage (every new plan: no PBEsol stage receives a correction) the website and the Methods output show them as a limitation, and no
correction is applied (decision C, 27 Dec 2026): r2SCAN has no long-range
dispersion, so layered and molecular solids are underbound, with interlayer
spacings too large and binding too weak (spec section 4.4 (ii)). The
standard is one flat method with no dispersion option, so that no hull mixes
energies with and without a correction (spec section 4.2). Records of policy 8 and earlier keep their
treatments.

Treatments are decided independently, and in records before v3.0.0 SOC, D3
and +U may share a PBE stage. The triggers are composition or connectivity screens, not proof that a
treatment is required.

**Spin rule (method considerations policy v8, unchanged in v9).** Every structure runs
spin-polarised, as in the Materials Project, whose calculations are all
performed "with spin polarization on and with magnetic ions in a high-spin
ferromagnetic initialization" (Materials Project documentation, Methodology:
Calculation details,
https://docs.materialsproject.org/methodology/materials-methodology/calculation-details).
The starting moments are those of pymatgen's `MPRelaxSet` (section 6). Spin
polarisation can only lower or keep the energy: a non-magnetic material
converges to the same result as without it. The consideration is
`spin.always_on`; policy v1-v7 raised `spin.composition_screen` only for the
elements below, which records of that period keep.

The **spin screen** (Ti, V, Cr, Mn, Fe, Co, Ni, Mo, Tc, Ru, Rh, Re, Os, Ir, a
lanthanide Ce-Yb, or U, Np, Pu, Am, Cm, Bk, Cf) no longer decides whether spin
is on. It still decides two things:

- phonon workflows are non-magnetic (`ISPIN = 1` on the relaxation and the
  forces). Spin is recorded as not applied ("phonons are non-magnetic", code
  `spin_not_applied_phonons_non_magnetic`), and a structure with a screen
  element is refused (`phonons_structure_requires_unsupported_treatment`);
- structure searches are spin-polarised on every step with MP24's start moments (INCAR policy 6,
  section 10; before it they took the element screen for spin).

Known limitations of the spin rule:

- calculations start ferromagnetic and are not searched over other magnetic
  orderings, so they can converge to a ferromagnetic or metastable state
  rather than an antiferromagnetic or ferrimagnetic ground state (Horton,
  Montoya, Liu and Persson, npj Comput. Mater. 5 (2019),
  doi:10.1038/s41524-019-0199-7), for example in alpha-O2;
- a non-magnetic material can keep a small spurious moment if the
  self-consistent cycle does not relax it to zero. This includes automatic
  SOC stages of non-magnetic heavy-element compounds (for example PbTe or
  Bi2Se3), which now start from the default moments rather than zero, break
  time-reversal symmetry from the first step and may need extra SCF steps;
- comparability: records made under policy v1-v7 ran with `ISPIN = 1` unless
  the structure contained a screen element. Every record keeps its policy
  version and its stages' spin state; energies are compared only between
  records with the same spin state, and earlier records are not re-run.

Spin-polarised stages cost more: the automatic walltime descriptor doubles
for `ISPIN = 2` (`backend/calculations/automatic_resources.py`), about 1.7 times the
estimated time per SCF step; the automatic memory model doubles its
wavefunction term for `ISPIN = 2` as well (policy 3).

**van der Waals rule (method considerations policy v7).** Bonds are assigned
by pymatgen's CrystalNN (Pan et al., Inorg. Chem. 60, 1590 (2021),
doi:10.1021/acs.inorgchem.0c02996), and the dimensionality of the bonded
network is Larsen's (Larsen, Pandey, Strange and Jacobsen, Phys. Rev.
Materials 3, 034003 (2019), doi:10.1103/PhysRevMaterials.3.034003), as
implemented in `pymatgen.analysis.dimensionality.get_dimensionality_larsen`.
Dimensionality 2 (layers) raises `dispersion.two_dimensional_connectivity`,
as before. Dimensionality 0 (discrete molecules or atoms: a molecular solid)
raises `dispersion.zero_dimensional_connectivity`, added in policy v7. Both
apply the same correction, DFT-D3 (Grimme, Antony, Ehrlich and Krieg,
J. Chem. Phys. 132, 154104 (2010)) with Becke-Johnson damping (Grimme,
Ehrlich and Goerigk, J. Comput. Chem. 32, 1456 (2011)), `IVDW = 12`, to the
same stages. Dense metals, ionic solids and covalent frameworks are
three-dimensional and do not receive D3, which tends to overbind them.

*From v3.0.0 neither trigger applies D3 to any stage of a new calculation*
(r2SCAN spec section 4.2, applied to PBEsol phonons by the section 13.1
note, 1 Jan 2027): both are shown as the stated dispersion limitation, and
the automatic placement code was removed. The rule above, and the
limitations below, describe PBE records up to v2.0.0, which stay readable.

Known limitations of the published bonding method, accepted as they are
(BMD adds no exclusion rules of its own):

- CrystalNN does not bond a molecular ion to its counter-ion through
  hydrogen contacts, so ammonium salts such as NH4Cl are zero-dimensional
  and receive D3 although they are ionic solids;
- hydrogen bonds are not bonds here, so ice is zero-dimensional and
  receives D3;
- solid noble gases (Ar, Xe) are zero-dimensional and receive D3, as
  intended for van der Waals solids;
- a single molecule in a vacuum box is zero-dimensional and receives D3;
- a molecular crystal under compression can read as two-dimensional (a model of
  solid I2 does at 5 % isotropic compression); it still receives D3.

If the dimensionality analysis fails, the observation is recorded as
`not_determined` with the error as its reason, the managed plan records it as
`dimensionality_not_determined`, and the plan is admitted; no
dimensionality-specific card is shown, and the general dispersion limitation
stays in the standard statement on every plan. bmd-compute does not refuse a
calculation on its own analysis (only VASP decides).

History: until 1 Jan 2027 a failed analysis (then recorded as
`analysis_failed`) made a managed Desired Output fail closed before preview,
preparation or submission, because it decided automatic DFT-D3(BJ). The
refusal was removed with D3 placement (r2SCAN spec section 13, 1 Jan 2027).

SOC stages run `vasp_ncl` with `LSORBIT = True`, `LNONCOLLINEAR = True`,
`ISYM = 0`, `SAXIS = 0 0 1`, `GGA_COMPAT = False` and no `ISPIN`; Custodian's
`auto_gamma` is disabled so the executable cannot switch to `vasp_gam`.

HSE06 + SOC is not supported for new calculations (admission policy
`bmd_compute.new_calculation_admission` v1). This is a product-support
limitation: the combination can be exceptionally computationally expensive
and may need system-specific convergence and resource settings. It is not a
statement that HSE06 + SOC is scientifically invalid. When the heavy-element
SOC trigger fires for Electronic density of states or Electronic band
structure, BMD keeps the HSE06 workflow unchanged, omits SOC from its HSE06
stages, records the omission in `automatic_treatments.omitted_treatments`, and
shows a red warning before submission: SOC may significantly affect the
predicted electronic structure of heavy-element materials, including band
ordering and band gaps. No semi-local + SOC DOS or Band Structure stage is
substituted. Energy only, and the final static of Relaxed Energy, keep
automatic SOC on the r2SCAN Static Energy. Explicit
HSE06 + SOC requests (Custom workflows, legacy form fields) are rejected.
Records of earlier HSE06 + SOC runs remain readable and keep their own
runtime behaviour.

## 3. Stage methodology

Values marked (adopted) come from the pinned atomate2/pymatgen input sets
rather than from bmd-compute's own stage settings. They are declared v1
methodology all the same: a dependency change must reproduce them
deliberately.

Common to every PBEsol and HSE06 stage: PBE_64 POTCARs (section 5: MP24's choices; until v3.0.0 atomate2's on a Custom PBE DOS or band structure chain), `GGA = PS` on PBEsol stages, `EDIFF = 1e-6`,
`PREC = Accurate`, `LREAL = False`, `ADDGRID = True` (not on Geometry
Optimisation, see below), `LASPH = True` (adopted) and at most `NELM = 200`
electronic steps (adopted). On Geometry Optimisation
stages `PREC` and `LREAL` are also adopted values. Stages without spin
polarisation or SOC set `ISPIN = 1` explicitly.

### The r2SCAN standard (BMD standard version 3)

Protocol `bmd_compute.r2scan_standard/1`
(`backend/calculations/r2scan_standard.py`; `docs/r2scan-standard-spec.md`
section 2.3). Three stages, each marked with the stage option
`r2scan_standard` (job `pre_relax`, `relax` or `static`) and built from
atomate2 0.1.5's own maker with its own default input set:

| Setting | PBEsol pre-relaxation | r2SCAN relaxation | r2SCAN Static Energy |
| --- | --- | --- | --- |
| atomate2 maker | `MP24PreRelaxMaker` | `MP24RelaxMaker` | `MP24StaticMaker` |
| Functional | PBEsol (`GGA = Ps`) | r2SCAN (`METAGGA = R2scan`) | r2SCAN |
| Plane-wave cutoff | `ENCUT = 680` eV, `ENAUG = 1360` eV | same | same |
| Electronic convergence | `EDIFF = 1e-5`, `ALGO = Normal` | same | same |
| Ionic relaxation | `IBRION = 2`, `ISIF = 3`, `EDIFFG = -0.02` eV/Å, `NSW = 99` | same | `NSW = 0` |
| Smearing | Gaussian, `ISMEAR = 0`, `SIGMA = 0.05` eV | same | tetrahedron, `ISMEAR = -5` |
| K-points | `KSPACING = 0.22` Å⁻¹ (no previous job) | `KSPACING` from the pre-relaxation's band gap | `KSPACING` from the relaxation's band gap |
| Carried over | none | `WAVECAR`, `CHGCAR` of the pre-relaxation | `WAVECAR`, `CHGCAR` of the relaxation (`CHGCAR` only into a spin-orbit static) |
| Other | `PREC = Accurate`, `LREAL = False`, `LASPH = True`, `LMIXTAU = True`, `LMAXMIX = 6`, `NELM = 200` | same | same, plus `LELF = True`, `KPAR = 1` |

These are the MP24 input sets' values, not BMD's: BMD sets only the job
name, Custodian's handlers (Custodian policy 2, section 8), `NCORE` from the
execution resources, `ISPIN` from the always-on spin rule (section 2) and,
on a static of a structure that triggers SOC, BMD's SOC tags and starting
moments (sections 2 and 6, which also remove `ISPIN` and `LELF`). A
spin-orbit static copies no `WAVECAR`: `vasp_ncl` cannot read the collinear
relaxation's wavefunctions, so Custodian deleted it and VASP restarted from
scratch (run plumbing, from 2 Jan 2027; before it every SOC static copied
`WAVECAR`). No BMD
cutoff rule, cutoff record or geometry-convergence controller is attached
(spec section 2.7). The k-point spacing follows atomate2's `auto_kspacing`
(section 4). POTCARs are the MP24 input sets' choices (section 5).

### PBEsol Geometry Optimisation: BMD Standard Geometry Relaxation v2

Used, from BMD standard version 3, only by the declared exceptions, in PBEsol
from v3.0.0 (PBE before): the Phonons workflow and Custom workflows, which
reach it only as the precursor of a PBEsol DOS, band structure or phonon
calculation (decision D1). A Custom PBEsol relaxation directly followed by an
r2SCAN relaxation is not this stage: it is built as the standard's
`MP24PreRelaxMaker` (r2SCAN spec section 13.5). The HSE06
density of states and band structure used it until spec PR 7.

Protocol `bmd_compute.geometry_relaxation/2` (v1.11.0 and earlier: version 1, with the adaptive geometry convergence below)
(`backend/calculations/geometry_relaxation.py`). Every Desired Output that
relaxes a structure runs two Geometry Optimisation stages with the same
Hamiltonian (theory and modifiers), POTCARs and cutoff; pass 2 starts from
pass 1's structure and magnetic moments with a newly constructed plane-wave
basis (no WAVECAR or CHGCAR is carried over).

| Setting | Pass 1 | Pass 2 |
| --- | --- | --- |
| Plane-wave cutoff | `ENCUT = 680` eV, `ENAUG = 1360` eV (common settings) | same |
| Electronic convergence | `EDIFF = 1e-6` | `EDIFF = 1e-7` |
| Force convergence | `EDIFFG = -0.01` eV/A | `EDIFFG = -0.001` eV/A |
| Ionic relaxation | `IBRION = 2`, `ISIF = 3` (`ISIF = 2` for the Custom ions-only option) | same |
| Ionic step limit | `NSW = 99` (adopted) | same |
| Electronic algorithm | `ALGO = Fast` | same |
| Smearing | Gaussian, `ISMEAR = 0`, `SIGMA = 0.2` eV | same |
| Precision | `PREC = Accurate`, `LREAL = False`, `LASPH = True`, no `ADDGRID` | same |
| Custodian | BMD handlers without LargeSigmaHandler | same |

POTCAR record (`potcar_identity`): the POTCAR datasets the executable input
generator selects for the structure, with TITEL, ENMAX and SHA-256 read from
the versioned metadata `backend/calculations/potcar_enmax_PBE_64.json`
(generated from the POWER PBE_64 library by
`backend/calculations/potcar_enmax_metadata.py`; header values and dataset
SHA-256 only, never POTCAR contents), is frozen into each Geometry
Optimisation, Static Energy and phonon force stage at planning. It decides
no setting. Before any stage runs, the run checks the recorded values against
the POTCAR files VASP reads (`runtime_environment.json`, key
`plane_wave_cutoff_potcars`, named in v1.11.0); a phonon force stage must
record the same POTCARs as the relaxation that produced its structure.
Missing or inconsistent metadata fails planning.

v1.11.0 (feb3628) and earlier used a species-dependent cutoff instead,
`bmd_compute.plane_wave_cutoff/1`: `ENCUT = ceil(1.3 x max ENMAX / 50 eV) x
50 eV`, frozen with the same record; a Static Energy ran at `max(620 eV, that
cutoff, the producing relaxation's cutoff)` (`static_energy_cutoff/1`) and
no stage set `ENAUG`. Stored records of that rule still validate when their
results are read; v2.0.0 replaced the rule by the common settings.

No LargeSigmaHandler and no `ADDGRID`, so the relaxed structure is a minimum
of the same smearing and Hamiltonian as the phonon displacement forces that
may consume it.

Cell convergence: VASP's ionic convergence (the `EDIFFG` force criterion) is
reported as VASP records it. The final relaxation's stress tensor, hydrostatic
pressure, largest stress component, volume and lattice-parameter changes and
ionic step count are reported as plain values (`geometry_relaxation` in the
results), with no BMD threshold or label, for the final relaxation of every
plan. They are recorded only and never fail or stop a calculation; VASP's own
convergence decides. (v1.11.0 and earlier classified them against indicative
levels: |P| <= 1 kbar and every component <= 2 kbar, review up to 5 kbar, and
a final-pass volume change above 0.5 % flagged for review. v2.0.0 removed the
levels, Lee Burton, 28 Dec 2026: "just take these kbar old criterions out".
Results are parsed when they are shown, so runs made before v2.0.0 also show
the plain values.)

Every stage sets `LORBIT = 11` (common settings, output only), so VASP
writes site-resolved magnetic moments.

Removed in v2.0.0: the adaptive geometry convergence
(`bmd_compute.geometry_convergence/1`). In v1.11.0 (feb3628) and earlier,
after pass 2 and inside the same SLURM allocation, a single point of the
relaxed geometry at `Ep = max(700 eV, E0 + 300 eV)` was checked against BMD's
thresholds (maximum residual force <= 0.001 eV/A, |P| <= 1 kbar, largest
|stress component| <= 2 kbar, and for spin-polarised runs moments within
0.1 mu_B); a rejected geometry got one refinement relaxation at
`E1 = E0 + 150 eV` and one more probe, and a second rejection, a magnetic
state change, missing evidence or a short remaining walltime stopped the
workflow. Only one BMD Geometry Relaxation was allowed per workflow. v2.0.0
removed the controller, its thresholds and the one-relaxation limit (Lee
Burton, 28 Dec 2026: "vasp is the software that decides to abort or not. lord
knows it does it often enough we are not adding more"): nothing BMD decides
stops a relaxation, and a workflow may contain more than one BMD Geometry
Relaxation, each pass 2 directly after its own pass 1. Runs made with the
controller keep their record (`geometry_convergence/geometry_convergence.json`)
and accepted geometry (`geometry_convergence/accepted/`), which the results,
monitoring and Methods readers still show
(`backend/calculations/geometry_convergence.py`, a reader of those records
only).

Every stage after a relaxation (statics, DOS, band structures, phonon
forces) runs at the same common settings, so no downstream cutoff rule is
needed (v1.11.0: a static at `max(620 eV, its own cutoff, the relaxation's
cutoff)`, PBE restarts at the static's, HSE06 DOS and band structure at
620 eV, phonon forces at the relaxation's cutoff).

Custom workflows keep their explicit stages. A Custom Geometry Optimisation
uses the common settings, no `ADDGRID` and no LargeSigmaHandler, with
pass-1 convergence, or pass-2 convergence when it directly feeds a phonon
force stage. The canonical pair can be requested by marking two consecutive,
identical Geometry Optimisation stages with the stage option
`{"geometry_relaxation": {"protocol": "bmd_compute.geometry_relaxation", "version": 2, "pass": 1}}`
(then `"pass": 2`; version 1, v1.11.0 and earlier, is accepted only on stored
workflows); recipe `geometry_relaxation` lists it, and the browser's
Custom builder adds the pair with **Add BMD Geometry Relaxation (two passes)**
(the two passes keep identical theory and Advanced Options; removing either
removes both). **Add Stage** still adds a single, unmarked stage.

A stored plan is never rebuilt by v2.0.0: a run keeps the runtime package
it shipped with. (v1.11.0 rebuilt workflows recorded before the protocol at
`ENCUT = 580` eV, `EDIFF = 1e-6`, `EDIFFG = -0.01`, `ADDGRID = True`, or
700 eV / `1e-7` / `-0.001` for the relaxation feeding phonons.)

The smearing is the pymatgen choice for a system whose band gap is not yet
known; BMD adopts it for all relaxations and sets it explicitly, so it never
follows previous-stage band-gap evidence.

### PBEsol Static Energy

From BMD standard version 3 this is, in Custom workflows, the precursor of
a PBEsol DOS or band structure (decision D1; PBE until v3.0.0), and, until INCAR policy 6, the
static of the structure-search ranking step (section 10; from policy 6 the
ranking step is the MP24 r2SCAN static); Energy only, Relaxed Energy and
(from spec PR 5) the phase-diagram static use the r2SCAN Static Energy above.
Until spec PR 5 it was also the phase-diagram static.

| Setting | Value |
| --- | --- |
| Plane-wave cutoff | `ENCUT = 680` eV, `ENAUG = 1360` eV (common settings; v1.11.0: `max(620 eV, plane_wave_cutoff/1, the relaxation's cutoff)`, `static_energy_cutoff/1`, decided 19 Dec 2026) |
| Electronic algorithm | `ALGO = Normal` |
| Smearing | tetrahedron with Bloechl corrections, `ISMEAR = -5` (`SIGMA = 0.05`); on a mesh with fewer than 4 k-points (for example a molecule in a large box, or Gamma only) BMD sets `ISMEAR = 0`, `SIGMA = 0.05` itself (`bmd_compute.static_smearing` v2) |
| DOS sampling | `NEDOS = 4001`, `LORBIT = 11` |
| K-points | Gamma-centred, spacing 0.020 Å⁻¹, ceil rule (section 4) |


### PBEsol Density of States and Band Structure (Custom only)

Non-self-consistent (`ICHARG = 11`, `GGA = PS`) from the preceding PBEsol Static Energy
charge density, at the common `ENCUT` (680 eV). DOS uses `ISMEAR = -5`; on a mesh with
fewer than 4 k-points BMD itself sets `ISMEAR = 0`, keeping `SIGMA = 0.05`
(`bmd_compute.static_smearing` v2, the same rule as the Static Energy; before
25 Dec 2026 pymatgen made this substitution with only a warning). Band Structure uses
`ISMEAR = 0`, `SIGMA = 0.05` and `ISYM = 0` on the high-symmetry path.

### HSE06

All HSE06 stages use `LHFCALC = True`, `AEXX = 0.25`, `HFSCREEN = 0.2` and
`GGA = PE`.

| Stage | Settings |
| --- | --- |
| Geometry Optimisation (Custom) | relaxation settings above with `ALGO = Damped`, `TIME = 0.4`, `PRECFOCK = Fast` |
| Static Energy | `ENCUT = 680` eV, `ENAUG = 1360` eV (common settings; v1.11.0: 620 eV), `ALGO = Damped`, `TIME = 0.4`, `PRECFOCK = Accurate`, `ISMEAR = 0`, `SIGMA = 0.05` |
| Density of States | self-consistent on a uniform mesh, `ENCUT = 680` eV, `ALGO = Normal`, `PRECFOCK = Fast`, `ISMEAR = -5`, `NEDOS = 4001`, `NELMIN = 5` (adopted) |
| Band Structure | self-consistent on a uniform mesh plus a zero-weight path, `ENCUT = 680` eV, `ALGO = Normal`, `PRECFOCK = Fast`, `ISMEAR = 0`, `SIGMA = 0.01`, `NELMIN = 5` (adopted) |

HSE06 DOS may follow PBEsol or HSE06 Static Energy (or, in records, PBE); HSE06 Band Structure requires
HSE06 Static Energy. The Band Structure's `SIGMA = 0.01` is its default initial
value: when BMD Check's C2 assessment classifies the completed HSE06 static as
metallic, the stage starts from `SIGMA = 0.20` eV instead (`ISMEAR = 0` in every
case; uncertain or unusable evidence keeps 0.01, with the reason recorded in
`bmd_hse_band_sigma.json`; policy `bmd_compute.hse_band_structure_sigma` v1).
Custodian's LargeSigmaHandler may lower SIGMA during the run. Both are self-consistent. Atomate2 0.1.5's `HSEBSMaker`
may physically copy `CHGCAR` when given a previous-stage directory, but BMD's
generated HSE06 INCAR requests neither a fixed-charge-density nor a WAVECAR
restart (`ICHARG` and `ISTART` are absent). The preceding run still supplies the
structure, starting moments and `NBANDS` context described in section 7.

## 4. K-points

All meshes are Gamma-centred.

The r2SCAN standard (section 3) writes no KPOINTS file: VASP builds the mesh
from `KSPACING` with VASP's default `KGAMMA = .TRUE.` (Gamma-centred,
`N_i = max(1, ceil(2π|b_i| / KSPACING))`, `|b_i|` without the factor 2π as
below). atomate2's `auto_kspacing` sets
`KSPACING` from the previous job's band gap, and uses 0.22 Å⁻¹, the densest
value it can choose, when there is no previous job (the pre-relaxation, and
Energy only). Custodian's handlers may change the mesh or smearing at run
time; the corrections and the executed `KSPACING`, `ISMEAR` and `SIGMA` are
recorded per stage. The rules below apply to the PBEsol and HSE06 stages.

The PBEsol Static Energy uses BMD's static k-point standard (`bmd_compute.static_kpoints` v1):

- The mesh is `N_i = ceil(|b_i| / 0.020 Å⁻¹)`, where `|b_i|` is the length of reciprocal-lattice vector *i* without the factor 2π.
- This is the rule USPEX applies to `KresolStart`, and the one VASP applies to `KSPACING = 0.1257` with `KGAMMA = .TRUE.`.
- It is computed for the structure the stage runs on, for example the relaxed structure of a preceding Geometry Optimisation.

The other meshes are defined by a density per reciprocal-lattice volume (pymatgen `automatic_density_by_vol`):

| Stage | Sampling |
| --- | --- |
| PBEsol Static Energy (final and preparatory) | spacing 0.020 Å⁻¹, ceil rule (decided 16 Dec 2026) |
| Geometry Optimisation (PBEsol and HSE06), HSE06 Static Energy | reciprocal density 64 (adopted) |
| PBEsol Density of States | reciprocal density 100 (adopted) |
| PBEsol Band Structure | high-symmetry path, line density 40 |
| HSE06 Density of States | reciprocal density 100 |
| HSE06 Band Structure | uniform reciprocal density 64 plus a zero-weight high-symmetry path at line density 40 |

**Why the static mesh is denser** (lab decision, Lee Burton, 16 Dec 2026)

- BMD standards are meant to be definitive, so the same crystal must give the same energy per atom whatever cell it is described in.
- At reciprocal density 64, 1-atom and 2-atom cells of the same crystal differed by 4.2 meV/atom for Cu. For Au the difference was 5.5 meV/atom at spacing 0.04 Å⁻¹, which was enough to mis-rank an Au structure search.
- At spacing 0.020 Å⁻¹, Au, Cu, Si and MgO all agree to within 0.52 meV/atom, and identical Au cells agree to within 0.125 meV/atom (POWER, Dec 2026).
- The rule is uniform for all materials, with no band-gap-dependent choice.
- It costs about 5× per static for small metallic cells, and less for insulators with larger cells.
- The rule was validated on PBE statics; HSE06 statics keep reciprocal density 64.

For historical HSE06 + SOC records (no longer accepted for new calculations),
HSE06 Band Structure lists every point of its uniform mesh with equal weight
(because `ISYM = 0`), and HSE06 DOS keeps its automatic mesh, which VASP
expands over the full zone.

## 5. POTCARs

One POTCAR table per calculation, chosen by its last stage
(`backend/calculations/potcar_symbol_set.py`). Every submission records the
species -> POTCAR mapping each stage's generator resolves (`potcar.stages` in
`submission.json`), so the tables themselves are not reproduced here.

- **MP24's choices, for every calculation but one:** the r2SCAN standard,
  the HSE06 density of states and band structure on its geometry, the
  phonon workflow and the structure search. They are the choices of
  pymatgen's `MP24RelaxSet`/`MP24StaticSet` (`PBE64Base.yaml`, still the
  PBE_64 library), adopted unmodified for all 26 elements where they differ
  from atomate2's (Lee Burton, 27 Dec 2026; `docs/r2scan-standard-spec.md`
  section 2.6): for example Ni -> `Ni_pv`, Fe -> `Fe_pv`, Ti -> `Ti_pv`,
  Mo -> `Mo_pv`, V -> `V_pv`, Bi -> `Bi`, and ten lanthanides with the 4f
  electrons in the valence (`_h`). Metadata:
  `potcar_enmax_PBE_64_mp24.json`.
- **atomate2's choices, for a Custom PBE density of states or band
  structure and its PBE precursors, in records before v3.0.0** (decision
  D1; from v3.0.0 the Custom PBEsol chains use MP24's choices, r2SCAN spec
  section 13, question A1): the pinned atomate2
  generator configuration (`_BASE_VASP_SET`), for example Ni -> `Ni`,
  Fe -> `Fe`, Ti -> `Ti_sv`, W -> `W_sv`, Mo -> `Mo_sv`, V -> `V_sv`,
  Bi -> `Bi_d`, O -> `O`. Metadata: `potcar_enmax_PBE_64.json`.

History: until spec PR 7 (v1.11.0 included) every PBE and HSE06 stage used
atomate2's choices.

## 6. Starting magnetic moments

Spin-polarised stages start from the pymatgen/Materials Project default moments
of the pinned input set (`MPRelaxSet`: ferromagnetic, for example 5 uB on Fe,
Mn and Ni, 0.6 uB for elements without a listed value, so 0.6 uB on Si or O).
SOC stages use vector moments along `SAXIS`. Every automatic SOC stage of a
Desired Output is Spin Polarised (policy v8), so it starts from those same
moments whatever the spin screen says, PbTe and Bi2Se3 included, and VASP
lets them evolve under the self-consistent field (lab decision, December
2026: pymatgen defaults everywhere). A Custom SOC stage keeps the earlier
rule: those moments when the stage is Spin Polarised or the structure
contains an element of the spin screen of section 2, otherwise zero.

Per-site starting moments (r2SCAN spec PR 8). A user may give one starting
moment per site (website: "Starting magnetic moments (optional)"; Machine
API: `structure.starting_magnetic_moments`), for example an antiferromagnetic
order such as AFM-II NiO or MnO. They are recorded with the structure in the
plan and become the structure's `magmom` site property, which the input set
takes as the first stage's MAGMOM in place of the defaults above; later
stages start from the previous stage's moments as before. The settings are
otherwise unchanged, and VASP lets the moments evolve.

### Validation plans (Machine API only; not the BMD standard)

For the V0 check of the k-point rule (r2SCAN spec PR 8), the Machine API
offers the Relaxed Energy workflow with every job's KSPACING multiplied by a
factor (policy `bmd_compute.validation_kspacing` v1; `0.9` only, so 0.198 1/A
for a metal where the standard uses 0.22). Nothing else changes. These plans
are not the BMD standard: they are never offered in the browser, their plan,
results and Methods say "not the BMD standard", and a validation run cannot
unlock a phase diagram (its k-point rule is not the standard's; register
RC-004). No coarser factor is offered: MP24's Custodian `KspacingMetalHandler`
stays on everywhere, validation plans included, and reruns a metal coarser
than 0.22 1/A at 0.22, so a metal's mesh is never coarser than the
standard's (Lee Burton, 1 Jan 2027). Insulators keep MP24's gap-dependent
KSPACING.

## 7. Stage chaining

- Each stage after the first starts from the previous stage's final
  structure.
- PBEsol DOS and Band Structure read the previous stage's charge density
  (`ICHARG = 11`) and must match its SOC and DFT+U settings.
- PBEsol and HSE06 DOS and Band Structure take `NBANDS` from the previous stage
  (1.2 x its `NBANDS`) and must match its SOC setting.
- DOS and Band Structure must directly follow a Static Energy stage:

  | Analysis stage | after PBEsol Static Energy | after HSE06 Static Energy |
  | --- | --- | --- |
  | PBEsol DOS / PBEsol Band Structure | yes | no |
  | HSE06 DOS | yes | yes |
  | HSE06 Band Structure | no | yes |

  PBEsol DOS and Band Structure need a PBEsol Static Energy because they read its
  charge density; that is the only electronic hand-off between stages. HSE06
  DOS and Band Structure are self-consistent on their own meshes and take only
  the structure, `NBANDS` and starting moments from the Static Energy stage.
  The Electronic density of states Desired Output uses HSE06 Static Energy;
  PBEsol Static Energy -> HSE06 DOS is a supported Custom option.
- No WAVECAR is carried between stages.

### What differs from the pre-execution reference

Previews and input references are generated before execution, for every stage
from the submitted structure and without any previous-stage output. At run
time, stage 2 onwards is generated with the outputs of the stage before it, so
these fields can legitimately differ from the reference:

- the structure (the previous stage's relaxed structure);
- starting magnetic moments of spin-polarised stages without SOC (the
  previous stage's final moments); SOC stages keep the section 6 moments;
- k-points and band-structure paths, regenerated for the relaxed cell;
- `NBANDS`, derived from the previous stage;
- `SIGMA` on HSE06 DOS, which follows the previous stage's band gap and has no
  effect with `ISMEAR = -5`;
- the initial `SIGMA` on HSE06 Band Structure (0.20 eV when BMD Check C2
  classifies the preceding HSE06 static as metallic, section 3);
- PBEsol DOS/Band Structure starting from the previous charge density.

Such differences are expected consequences of this methodology, not
methodology deviations. Custodian error corrections at run time are recorded
separately by Custodian.

## 8. Success, failure and the execution model

- A stage is successful only if atomate2/emmet judge it converged
  (electronically, and ionically for relaxations, within `NELM` and `NSW`).
  An unsuccessful stage fails the workflow and no dependent stage runs; BMD
  sets this explicitly on every stage rather than inheriting atomate2's
  configurable default.
- A workflow runs in one SLURM allocation. Reaching the walltime (`TIMEOUT`)
  or any failure ends the run as failed.
- Results are read for a job in any state SLURM ended it in (for example
  `COMPLETED`, `FAILED`, `CANCELLED` or `TIMEOUT`), stage by stage. A stage is
  finished when its `vasprun.xml` parses completely. A finished stage VASP
  converged (pymatgen's `converged_electronic`, and `converged_ionic` for
  relaxations) returns its values; one VASP did not converge returns no values,
  only "VASP did not converge this stage (electronic: NELM reached / ionic: NSW
  reached); no result is provided", naming the part that failed. Without a
  readable verdict the values are returned marked "Convergence not assessed
  (BMD defect): <reason>". The page states the state the job ended in (Lee
  Burton, 28 Dec 2026; up to v1.11.0 results were loaded only for a completed
  run, from its final stage).
- Running again is a new submission attempt in a new run directory; completed
  stages are not reused. Continuing a workflow across allocations is not part
  of v1.
- Custodian (policy `bmd_compute.vasp` version 2): the r2SCAN standard's
  three stages run atomate2 0.1.5's default handlers (`DEFAULT_HANDLERS`),
  `LargeSigmaHandler`, `IncorrectSmearingHandler` and `KspacingMetalHandler`
  included; `KspacingMetalHandler` resets `KSPACING` to 0.22 Å⁻¹ when a run
  set up for a gapped material turns out metallic. Only
  `FrozenJobErrorHandler` is excluded, an operational choice on POWER, not a
  setting of the method. The PBEsol relaxations and phonon forces of the
  declared exceptions keep their exclusion of `LargeSigmaHandler` (section 3).
  Every stage's corrections are recorded in its run record.

## 9. Handled by the frozen stack and records

These affect generated inputs but are fixed by the pinned stack and recorded
rather than declared individually: pymatgen's band-gap-dependent smearing
mechanics, symmetry precision, `LMAXMIX` (set by pymatgen's rule and verified
for +U stages), the Custodian handler set (recorded per stage), the fixed
automatic `NCORE = 4` policy on eligible stages for validated resource
selections, and the runtime parity check that stops a run whose parity-critical
packages or input-altering atomate2 settings differ from preparation.

Output-writing flags (for example `LCHARG`, `LWAVE`, `LVTOT`, `LAECHG`, `LELF`)
are not part of the declared methodology.

## 10. Structure searches (USPEX) — provisional

Status: **the five-step ladder is retained provisionally as the search's
screening and ranking methodology (Lee Burton, 6 Nov 2026).** Searches can
be submitted from the website (New structure, `/structure-searches`) and the
machine API when the service runs with
`BMD_STRUCTURE_SEARCH_EXECUTION=enabled` (`docs/deployment.md`); the
methodology itself stays provisional and is not validated. The design is in
`structure_search.md`. Execution status (7 Nov 2026): a frozen search plan
can be staged on POWER and verified there, and promoted to submission-ready
with its job script and resource acknowledgement (both validated for Si, plan
`sha256:014ef52c…0ebbc`, 7 and 10 Nov 2026); managed submission, monitoring and cancellation passed an operational acceptance on POWER (10 Nov 2026, a 15-minute Si job cancelled before it started), Managed scientific execution (18 Nov 2026): a complete managed
search (Si, shared-node profile 3 × 16 ranks, attempt 209898bc, job 23624369)
ran USPEX 25.0 and its VASP ladder to natural completion on POWER and was
accepted by the PI with a documented CPU-placement qualification; the
independent analyser's result is INCOMPLETE EVIDENCE
(`reference/uspex_pilot/execution_validation/ACCEPTANCE_209898bc.md`). This
establishes that BMD Compute can run a managed search correctly; it does not
validate USPEX's predictive methodology, which remains experimental. Between
intermediate ladder steps USPEX itself changes the structure (strained cells,
moved atoms); these changes are measured and reported and are accepted
provisionally (decision D2, 17 Nov 2026), not validated. Staging changes no
scientific input: the ladder, validity criteria and POTCARs below are what
the plan records. The values here are implemented in
`backend/structure_search/incar_policy.py` and `potcar.py` and pinned by
golden files in `tests/fixtures/structure_search/`.

Scope (`backend/structure_search/admission.py`, policy
`bmd_compute.structure_search_admission` v5): fixed-composition,
ambient-pressure (`ExternalPressure = 0`) searches with the BMD r2SCAN
standard. No composition is refused for a treatment.

Ladder (INCAR policy 6, BMD standard 3, r2SCAN spec PR 6; Lee Burton's
decisions Q-D1 to Q-D4 of 27 Dec 2026): steps 1–2 are the USPEX manual's
INCAR_1 and INCAR_2 with PBEsol (`GGA = PS`); steps 3–5 are the MP24 jobs of
the r2SCAN standard (section 2), read from the input set generator BMD's
ordinary calculations use: the PBEsol pre-relaxation, the r2SCAN relaxation
and the r2SCAN static, which ranks the candidates. The search sets only
`NCORE`, `KPAR`, `LWAVE`/`LCHARG` off and `ISPIN = 2`, and drops the
static's output-only flags (`LELF`, `LAECHG`, `LVTOT`, ...; energies are
unchanged). POTCARs are MP24's own table. No step carries DFT+U, DFT-D3 or
SOC: the MP24 standard has neither +U nor dispersion, and SOC reaches
finalists only (lab decision, 16 Dec 2026). The launch bridge writes per
candidate: `MAGMOM` from MP24's start moments on every step; `KSPACING` on
steps 3–5 (0.22 on step 3, then from the previous step's band gap by MP24's
own rule, computed by pymatgen as atomate2 does between jobs); and, after each
run of steps 3–5, Custodian's own `tet`/`dentet` and `KspacingMetalHandler`
corrections with a rerun, within atomate2's maximum of 5 corrections
(`structure_search.md`, "The MP24 ladder"). Candidates of one composition can
therefore be ranked on different meshes (a metal at 0.22, an insulator at up
to 0.5), as in MP24's own data. `LargeSigmaHandler` and Custodian's other
handlers are not reproduced in the search.

The finalist Desired Output is the phase-diagram static (`phase_diagram_static`,
recipe `bmd_compute.phase_diagram_static/2` from r2SCAN spec PR 5; `/1`, PR #100,
before), so search ground states can be placed on a BMD phase diagram. From
INCAR policy 6 the ranking step and the finalist statics are both r2SCAN,
so the 5 meV/atom finalist margin is taken on r2SCAN energies; the finalists
are r2SCAN single points at the geometries of the search's r2SCAN relaxation.

History (INCAR policy 4–5, v1.11.0, feb3628, and earlier): the ladder ran PBE
with BMD's composition-level treatments (`default_treatments.resolve_composition_treatments`:
element-screen spin, DFT+U, SOC), applied as BMD applied them (steps 1–4 as
Geometry Optimisation, step 5 as the PBE Static Energy except SOC), and from
version 5 (lab decision, 19 Dec 2026) DFT-D3(BJ) on step 4 of a candidate
whose bonded connectivity was 0D or 2D, decided per candidate by the launch
bridge. Until INCAR policy 6 the ranking step was PBE (with +U where BMD
applied it) while the finalist energies were r2SCAN. Records of those
searches keep their own treatments; the plan of a finalist is refused if a
dispersion setting remains.
Removing D3 never removes SOC: a finalist whose ordinary Static Energy would apply SOC and
whose phase-diagram static would not is refused before anything is submitted.
SOC finalist statics start from pymatgen's default moments (method considerations v8; 0.6 μB
for Au) and VASP evolves them; for each finalist static the final total and largest site
moments are reported as VASP wrote them (`finalists.soc_moment_check` v2), with no BMD
threshold or label. Up to v1.11.0 (feb3628) they were labelled "collapsed" or "review"
against provisional tolerances (0.01 μB/atom total, 0.05 μB per site).
Final energies of search finalists are not search-specific: each finalist is planned as BMD Compute's
r2SCAN Static Energy of its structure at the search geometry, without dispersion (Desired Output
`phase_diagram_static`, above; `backend/structure_search/finalists.py`,
`main.plan_calculation_request`), so it receives every other treatment, SOC included, exactly
as a known structure submitted directly does (lab decisions, 16 and 19 Dec 2026, superseding
the Relaxed Energy finalist calculation of 9 Dec 2026).
The search geometry is already relaxed at BMD geometry settings by the USPEX ladder, so no
further relaxation is made.

Finalist selection (`bmd_compute.structure_search_finalist_selection` v2, lab decisions of
16 and 28 Dec 2026): every candidate whose ranking energy per atom is within **5 meV/atom**
of the lowest is a finalist and gets its own final static. There is no fixed count: more
than 10 finalists are recorded with a warning and never truncated. BMD groups no candidates;
USPEX's own fingerprint tolerance (`toleranceFing`, USPEX 25.0 manual §4.9) is the only
duplicate removal. Lee Burton, 28 Dec 2026: "yes remove the bmd grouping. its also implicit
when you report that uspex found a structure that its internal mechanisms were being used,
warts and all". History: policy 1 (v1.11.0, feb3628, and earlier) grouped the candidates
with pymatgen's `StructureMatcher` (`ltol 0.1`, `stol 0.2`, `angle_tol 3°`) and gave each
group one finalist, its lowest member.

Role of the ladder: **search-grade screening and ranking only.** It is not
the BMD Standard Geometry Relaxation of section 3 and its energies are never
reported as BMD final energies. The finalists (every candidate within
5 meV/atom of the lowest) are ranked by their BMD Static Energies, with SOC where
BMD applies it. On the website the finalists are selected and planned when the search's
results are fetched, and submitted only after the user confirms them and their total
core-hours (`compute_api/structure_search_browser_finalists.py`; `structure_search.md`).

History: the ladder was proposed on 5 Nov 2026 (#65, PR #74) with the rule

> The final relaxation step must be consistent with the accuracy of BMD's
> Geometry Optimisation already implemented in bmd-compute. Before that,
> follow the USPEX default recommendations (manual §3.1).

so step 4 uses the INCAR settings of BMD Geometry Optimisation pass 1 and a
ranking single point follows it. The 6 Nov decision keeps those settings but
not the claim of equivalence. INCAR policy 6 (27 Dec 2026) replaces steps 3–5
with the MP24 r2SCAN standard's jobs; the claim of equivalence is still not
made, because USPEX changes the structure between steps.

Validity of a step's result as a fitness evaluation (6 Nov 2026; checked
by the launch bridge after every step, `backend/structure_search/step_validity.py`,
policy `bmd_compute.structure_search_step_validity` v2):

| Step | Electronic convergence | Ionic convergence | Valid energy |
| --- | --- | --- | --- |
| 1–3 | required | not required (reaching `NSW` allowed) | required |
| 4 | required | required | required |
| 5 | required | — (single point) | required (the ranking energy) |

Electronic convergence is pymatgen's `Vasprun.converged_electronic` (the
final ionic step's SCF loop ended before `NELM`) and ionic convergence is
`Vasprun.converged_ionic` (fewer ionic steps than `NSW`), as in BMD's result
parser. The energy is the final free energy
(`TOTEN`) in `vasprun.xml`, which must be present and finite. Only VASP's
exit status, a readable `vasprun.xml` and these rules decide (policy 2, Lee
Burton, 28 Dec 2026). A failure of BMD's own check, or a step with no rule,
is recorded `not_assessed` and the step counts. A step that exits 0 but
fails a criterion is reported to USPEX with status 118, one whose
`vasprun.xml` is missing, empty or unreadable with 119, and a failed VASP
run with its own status; in each case the files USPEX reads are withheld
(archived unchanged and renamed). On POWER (SLURM job 23406856,
6 Nov 2026) USPEX 25.0 rejected a candidate reported this way, for both a
step-2 electronic non-convergence (status 118) and a step-3 VASP failure
(status 7): its chain stopped, it was not run again and it was not listed
with an energy (`reference/uspex_pilot/validity_probe/results_23406856/`).
History: policy 1 (v1.11.0, feb3628, and earlier) also required `OUTCAR`'s
last `TOTEN` to equal `vasprun.xml`'s within 1e-5 eV and a readable
`CONTCAR` with as many atoms, refused files over 512 MiB, and counted a
failure of its own check as invalid evidence.

KPAR (proposed 5 Nov 2026, retained provisionally with `NCORE = 4` on
6 Nov 2026, subject to POWER validation): `KPAR = 1` on steps 1–3,
`KPAR = 4` on steps 4–5. Evidence from POWER (#59), on Si8 only:
- 6×6×6 mesh (20 irreducible k-points), 48 ranks: KPAR 1 took 12.5 s and
  KPAR 4 took 5.1 s (job 23367291).
- KPAR 4 with fewer k-points than KPAR (Γ only, and 2×2×2 and 4×4×4 meshes)
  ran normally and gave the same energy as KPAR 1 (job 23373151). KPAR above
  NKPTS is therefore safe, but leaves ranks idle.

Steps 1–3 use coarse meshes, so they keep KPAR 1. Steps 4–5 must meet BMD's
k-point density, and they carry most of the compute.

USPEX copies the same `INCAR_1 .. INCAR_5` into every candidate's
calculation, so nothing in them can depend on a particular structure. The
composition is fixed for a whole search, so the plane-wave cutoffs, which
depend only on the search's POTCARs, are set once per search.

| Step | Source | ISIF | IBRION / POTIM | NSW | ENCUT | EDIFF | EDIFFG | Smearing | PREC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | USPEX manual INCAR_1 | 4 | 2 / 0.02 | 65 | early | 1e-2 | 0.1 | MP (`ISMEAR = 1`), `SIGMA = 0.10` | Low |
| 2 | USPEX manual INCAR_2 | 4 | 1 / 0.30 | 55 | early | 1e-3 | 0.01 | MP, `SIGMA = 0.08` | Normal |
| 3 | USPEX manual INCAR_3 | 3 | 2 / 0.02 | 65 | relaxation | 1e-3 | 0.01 | MP, `SIGMA = 0.07` | Normal |
| 4 | screening relaxation with BMD Geometry Optimisation pass-1 INCAR settings | 3 | 2 | 99 | relaxation | 1e-6 | -0.01 | Gaussian, `SIGMA = 0.2` | Accurate |
| 5 | BMD Static standard (ranking) | 2 | -1 | 0 | ranking | 1e-6 | — | tetrahedron (`ISMEAR = -5`), `KresolStart` 0.020 | Accurate |

- **Steps 1–3** set only the tags of the manual's example INCARs, plus the
  search-wide tags below. They set no `ALGO`, `LREAL`, `LASPH`, `NELM` or
  `ADDGRID`.
- **Step 4** is a screening relaxation that uses the INCAR of BMD Geometry
  Optimisation pass 1 (section 3): the one BMD's own input generator writes
  for that stage for the search's elements, not a copy: `ALGO = Fast`,
  `LREAL = False`, `LASPH = True`, `NELM = 200`, no `ADDGRID`, and the values
  in the table. It is not the BMD protocol: no pass 2, no Custodian, and USPEX's k-point mesh. The provenance record
  (`step_4_incar_source`) says so.
- **Step 5** gives the energy USPEX ranks candidates by: the BMD Static
  standard (INCAR policy v4, Lee Burton, 16 Dec 2026). USPEX ranks on VASP's
  free energy F, not E0: in the Si8 pilot, individual 27 has
  F = −39.702683 eV and E0 = −39.702789 eV, and `Individuals_extended` shows
  −39.7027. The tetrahedron method has no smearing-entropy term, so F = E0.
  Step 5 is BMD's Static Energy after a relaxation as its generator writes it
  (`ALGO = Normal`, `ADDGRID = True`, `LASPH`, `NELM = 200`, `ISMEAR = -5`)
  on BMD's static k-point standard (section 4), which USPEX applies as
  `KresolStart` 0.020, with these changes:
  - SOC is not applied (finalists receive it);
  - `ISIF = 2` and `IBRION = −1` written explicitly;
  - the output-only flags (`NEDOS`, `LORBIT`, `LVTOT`, `LAECHG`, `LELF`)
    dropped. Section 9 excludes these from the methodology, and a search runs
    thousands of single points.

  INCAR policy v1–v3 used Gaussian `SIGMA = 0.05` on the relaxation mesh
  (`KresolStart` 0.04) here. In the Au pilot (Dec 2026) that single point
  mis-ranked fcc Au by about 12 meV/atom.

Cutoffs of INCAR policy 5 (v1.11.0; since policy 6 `ladder_cutoffs` gives the
early cutoff below on steps 1–2 and MP24's fixed 680 eV on steps 3–5):

- **relaxation** (steps 3–4): BMD's species-dependent relaxation cutoff,
  `bmd_compute.plane_wave_cutoff/1` (section 3 of v1.11.0; replaced by the
  common settings, 28 Dec 2026),
  `ENCUT = ceil(1.3 × max ENMAX / 50 eV) × 50 eV`. This is also the manual's
  "+30–40 %" for the volume-changing steps. It is resolved by the same
  function and versioned ENMAX metadata as every BMD Geometry Optimisation,
  and the resolved record is part of the search's INCAR provenance.
- **ranking** (step 5): `max(620 eV, relaxation cutoff)`. This is the static
  rule of section 3.
- **early** (steps 1–2): `ceil(1.0 × max ENMAX / 50 eV) × 50 eV`, the
  manual's default cutoff. It is never below a POTCAR's ENMAX.

| Search | Largest ENMAX | early / relaxation / ranking |
| --- | --- | --- |
| Si | 245.345 eV (`Si`) | 250 / 350 / 620 eV |
| Li₂O | 499.034 eV (`Li_sv`) | 500 / 650 / 650 eV |

Search-wide tags on every step: `ISPIN = 1`, `NCORE = 4`, `KPAR` (1 on
steps 1–3, 4 on steps 4–5), `LWAVE = False` and `LCHARG = False`. On step 4,
KPAR is the only tag the search adds to BMD's generated pass-1 INCAR; the
provenance record lists it. No step sets `PSTRESS` (pressure is set
only by `ExternalPressure` in `INPUT.txt`), `MAGMOM`, `NBANDS`, `NPAR`, DFT+U,
SOC or a dispersion correction. For every step, KPAR must divide the rank count of a relaxation, and NCORE
must divide ranks / KPAR. Both are checked in code; the rank count is a
parameter, 48 by default. At 48 ranks, KPAR 4 gives 12 ranks per group,
which NCORE 4 divides. With KPAR 4 and NCORE 4, the rank count must be a
multiple of 16. NCORE = 4 comes from the lab's VASP notes on a single 3-atom
Sc₂C cell, so it is not a general result.

No ladder value is awaiting a lab decision.

Safety checks:
- every step's ENCUT must be at least the largest ENMAX of the search's
  POTCARs (code `encut_below_potcar_enmax`; with these rules it always
  passes);
- the ENMAX read from the copied POTCAR files must match the metadata the
  cutoffs were resolved from (`potcar_enmax_differs_from_cutoff_record`);
- BMD's generated pass-1 stage must use the same POTCARs and cutoff as the
  search's record (`bmd_stage_inputs_differ_from_search_record`).

K-points: USPEX builds each mesh from `KresolStart` (one value per step,
units 2π/Å). A formula-only request uses the provisional defaults
0.12, 0.10, 0.08, 0.04, 0.04 (`spec.DEFAULT_KRESOL_START`). BMD's k-point policy
(reciprocal density 64, section 4) corresponds to a spacing of
64^(−1/3) = 0.25 Å⁻¹, that is 0.0398 × 2π/Å; pymatgen's rounded meshes give
0.040–0.042. Steps 4 and 5 must therefore use `KresolStart` ≤ 0.04. How
USPEX rounds a `KresolStart` value to a mesh has not been compared with
pymatgen yet (Phase 0). The spec must give exactly five values; this is
checked before `INPUT.txt` is written (#67).

POTCARs: the same PBE_64 files and symbol choices as every other BMD
calculation (section 5), read from the pinned atomate2 relaxation generator
and copied from `<POTCAR repository>/POT_PAW_PBE_64/<symbol>/POTCAR` to
`Specific/POTCAR_<El>`. Each file's header must name the expected symbol
before it is copied; its ENMAX (read from the PSCTR parameter block, as
pymatgen reads it) and SHA-256 are recorded.

## 11. Inherited defaults that are scientific choices

BMD keeps the pymatgen/atomate2 defaults unless this document says
otherwise. The defaults below are scientific choices rather than mechanics,
so each is listed with its value, what sets it, the pinned versions it was
read at and its citation. Output flags and mechanics stay in section 9.
The same rows are held as data in `publication_methods/declared_defaults.json`,
and `tests/test_declared_defaults.py` checks them against
`constraints/scientific-runtime.txt` and the installed pinned stack (read
26 Dec 2026).

| Default | Value | Set by (pinned) | Citation |
| --- | --- | --- | --- |
| Electronic band path | Setyawan–Curtarolo, on the cell as given (not standardised); line density 40 (BMD) | pymatgen-core 2026.7.16 `HighSymmKpath` default `path_type`; atomate2 0.1.5 passes no `kpath_kwargs` | Setyawan & Curtarolo 2010 (verified) |
| Phonon q-path | Hinuma et al. (SeeK-path) | BMD sets atomate2 0.1.5 `kpath_scheme="seekpath"`; seekpath 2.1.0 | Hinuma et al. 2017 (verified) |
| DOS and Static Energy smearing | `ISMEAR = -5`; below 4 k-points BMD sets `ISMEAR = 0` with the stage's `SIGMA` (`static_smearing/2`), in place of pymatgen's own fallback, which only warned | BMD rule over pymatgen-core 2026.7.16 input sets | Blöchl, Jepsen & Andersen 1994 (verified) |
| k-point density rules | Γ-centred; static: spacing 0.020 Å⁻¹ (BMD); relaxation: reciprocal density 64; PBEsol DOS: reciprocal density 100 (adopted) | `static_kpoints/1`; atomate2 0.1.5 `_BASE_VASP_SET` and `NonSCFSetGenerator`; pymatgen-core `automatic_density_by_vol` | none needed for a density rule; Γ-centred meshes are stated, not cited |
| DFT+U values | Materials Project GGA+U set as shipped in pymatgen-core `MPRelaxSet.yaml` (Co, Cr, Fe, Mn, Mo, Ni, V, W d states, when O or F is present) | pymatgen-core 2026.7.16 `MPRelaxSet.yaml`, SHA-256 `c9b0a519…3083`, recorded per submission | pending: the source papers are not yet verified (see `docs/methods-gaps-spec.md` §4 and §8) |
| Starting magnetic moments | Materials Project defaults: ferromagnetic, per-element `MAGMOM` (for example 5 µB on Fe, Mn and Ni), 0.6 µB for elements without a listed value (section 6) | pymatgen-core 2026.7.16 `MPRelaxSet` | none: a starting guess, not a method |
| POTCAR symbol choices | atomate2 `_BASE_VASP_SET` choices (pymatgen's `MPScanRelaxSet` with atomate2's own updates) on PBE_64; BMD sets PBE_64 in place of atomate2's PBE_54 (section 5) | atomate2 0.1.5 | PAW references (verified) |

When a pin is raised, `tests/test_declared_defaults.py` fails until each
affected row is re-read at the new release, and a method rule with a
verified version range (such as the electronic band path) fails until the
range is re-verified (`tools/verify_citations.py check` names it).
